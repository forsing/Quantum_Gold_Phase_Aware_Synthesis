# Quantum_Gold_Phase_Aware_Synthesis 



# ================================================================
# Quantum_Gold_Phase_Aware_Synthesis_V1.py
# ================================================================
#
# Quantum Gold Phase-Aware Synthesis V1
#
# Inspired by Monit Sharma's Gold Compiler
#
# Historical Unitary Learning
# Complex Orthogonal Procrustes
# Recursive Cosine-Sine Decomposition
# Residual Phase Propagation
# Gray-Code Multiplexed Rotations
# Qiskit Elementary Gate Synthesis
# Coherent Quantum Memory
# Exact Density-Matrix Normalization
# Exact Meet-in-the-Middle MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# ================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import csv
import math
import random
import hashlib

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scipy.linalg import cossin

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# ================================================================
# CONFIGURATION
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



N = 39
K = 7

QUBITS = 3
DIMENSION = 1 << QUBITS

MEMORY_DIMENSION = 2

TRAIN_RATIO = 0.65
VALIDATION_RATIO = 0.175

MAX_RUN = 4

TOTAL_COMBINATIONS = math.comb(N, K)

LEFT_SIZE = 19
RIGHT_SIZE = N - LEFT_SIZE

LEARNING_STRENGTHS = (
    0.0025,
    0.005,
    0.010,
    0.025,
    0.050,
    0.100,
    0.200,
    0.400,
)

PHASE_SCALES = (
    0.25,
    0.75,
    1.50,
)

BATCH_SIZE = 256

MAP_BATCH_PAIRS = 180000

UNITARY_TOLERANCE = 1.0e-10
SYNTHESIS_TOLERANCE = 1.0e-9

EPS = 1.0e-14

DETAILS = False


# ================================================================
# DATA STRUCTURES
# ================================================================

@dataclass
class HistoryData:

    older: np.ndarray
    current: np.ndarray
    outcomes: np.ndarray

    phase: np.ndarray

    next_older: np.ndarray
    next_current: np.ndarray
    next_phase: np.ndarray


@dataclass
class CompiledUnitary:

    target: np.ndarray
    matrix: np.ndarray

    circuit: QuantumCircuit

    error: float
    rotations: int
    cnots: int


@dataclass
class Calibration:

    strength: float
    phase_scale: float

    validation_nll: float


@dataclass
class MapResult:

    values: tuple
    intensity: float

    unrestricted: tuple
    unrestricted_intensity: float

    partition: float

    inspected: int
    admissible: int


@dataclass
class PredictionResult:

    filename: str
    digest: str

    combination: tuple

    unitary: np.ndarray

    next_zero: np.ndarray
    next_one: np.ndarray

    log_probability: float

    calibration: Calibration


# ================================================================
# CSV INPUT
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl nije pronadjen: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if not lines:

        raise ValueError(
            f"Prazan CSV: {path.name}"
        )

    first = lines[0]

    if ";" in first:
        delimiter = ";"

    elif "," in first:
        delimiter = ","

    elif "\t" in first:
        delimiter = "\t"

    else:
        delimiter = None

    rows = []

    for line_number, line in enumerate(
        lines,
        start=1,
    ):

        if delimiter is None:

            fields = line.split()

        else:

            fields = next(
                csv.reader(
                    [line],
                    delimiter=delimiter,
                )
            )

        fields = [
            field.strip()
            for field in fields
        ]

        if len(fields) != K:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Ocekivano je sedam brojeva."
            )

        try:

            values = [
                int(field)
                for field in fields
            ]

        except ValueError as exc:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Neispravan celobrojni podatak."
            ) from exc

        if len(set(values)) != K:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Duplirani brojevi."
            )

        if min(values) < 1 or max(values) > N:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Broj izvan intervala 1-39."
            )

        rows.append(
            sorted(values)
        )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    if len(draws) < 150:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws


def encode_draws(draws):

    binary = np.zeros(
        (len(draws), N),
        dtype=np.int64,
    )

    binary[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1

    if not np.all(
        binary.sum(axis=1) == K
    ):

        raise RuntimeError(
            "Neispravno binarno kodiranje."
        )

    return binary


# ================================================================
# BASIC UTILITIES
# ================================================================

def format_combination(values):

    return " ".join(
        f"{int(value):02d}"
        for value in values
    )


def maximum_run(values):

    values = tuple(
        sorted(values)
    )

    if not values:
        return 0

    current = 1
    longest = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1

        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def check_combination(
    values,
    enforce_run=True,
):

    if len(values) != K:

        raise RuntimeError(
            "NEXT nema sedam brojeva."
        )

    if len(set(values)) != K:

        raise RuntimeError(
            "NEXT sadrzi duplikate."
        )

    if min(values) < 1 or max(values) > N:

        raise RuntimeError(
            "NEXT je izvan intervala 1-39."
        )

    if tuple(sorted(values)) != tuple(values):

        raise RuntimeError(
            "NEXT nije sortiran."
        )

    if enforce_run:

        if maximum_run(values) > MAX_RUN:

            raise RuntimeError(
                "Prekoracen maksimalni uzastopni niz."
            )


def check_unitary(matrix):

    size = len(matrix)

    identity = np.eye(
        size,
        dtype=np.complex128,
    )

    error = float(
        np.max(
            np.abs(
                matrix.conj().T
                @ matrix
                - identity
            )
        )
    )

    if not math.isfinite(error):

        raise RuntimeError(
            "Neispravna unitarna matrica."
        )

    if error > UNITARY_TOLERANCE:

        raise RuntimeError(
            f"Matrica nije unitarna | Greska {error:.12e}"
        )

    return error


# ================================================================
# CHRONOLOGICAL HISTORY
# ================================================================
#
# Za broj i u vremenu t:
#
# older   pojava u prethodnom poznatom kolu
# current pojava u poslednjem poznatom kolu
# phase   istorijska faza odredjena cekanjem,
#         promenom i prethodnim intervalom
#
# Predikcija t+1 koristi samo poznata kola do t.
#
# ================================================================

def build_history(binary):

    count = len(binary)

    older = np.zeros_like(
        binary
    )

    older[1:] = binary[:-1]

    phases = np.zeros(
        (count, N),
        dtype=np.float64,
    )

    last_seen = np.full(
        N,
        -1,
        dtype=np.int64,
    )

    previous_interval = np.zeros(
        N,
        dtype=np.float64,
    )

    transition_memory = np.zeros(
        N,
        dtype=np.float64,
    )

    for t in range(count):

        current = binary[t]

        active = current.astype(
            bool
        )

        repeated = (
            active
            & (last_seen >= 0)
        )

        previous_interval[
            repeated
        ] = (
            t
            - last_seen[
                repeated
            ]
        )

        last_seen[
            active
        ] = t

        waiting = np.where(
            last_seen >= 0,
            t - last_seen,
            t + 1,
        ).astype(
            np.float64
        )

        change = (
            current
            - older[t]
        )

        transition_memory = (
            0.80
            * transition_memory
            + 0.20
            * change
        )

        relative_wait = (
            waiting
            / (
                1.0
                + previous_interval
            )
        )

        phases[t] = (
            np.arctan(
                relative_wait
            )
            + 0.70
            * np.arctan(
                previous_interval / 7.0
            )
            + 0.85
            * transition_memory
        )

    return HistoryData(
        older=older[:-1].copy(),
        current=binary[:-1].copy(),
        outcomes=binary[1:].copy(),
        phase=phases[:-1].copy(),
        next_older=older[-1].copy(),
        next_current=binary[-1].copy(),
        next_phase=phases[-1].copy(),
    )


# ================================================================
# QUANTUM MEMORY TRAINING STATES
# ================================================================
#
# Memorijski kubit predstavlja napredovanje
# kroz istorijsku sedmorku.
#
# Tokom ucenja poznati ishodi odredjuju
# ciljne memorijske spinore.
#
# Tokom predikcije memorija se prenosi
# iskljucivo sintetizovanim kvantnim operatorima.
#
# ================================================================

def memory_spinor(
    selected_count,
    position,
):

    selected_count = np.asarray(
        selected_count,
        dtype=np.float64,
    )

    position = np.asarray(
        position,
        dtype=np.float64,
    )

    progress = (
        selected_count / K
    )

    spatial = (
        position / N
    )

    angle = (
        0.30
        + 0.95 * progress
    )

    phase = (
        math.pi
        * (
            progress
            - spatial
        )
    )

    return np.stack(
        (
            np.cos(angle),
            np.sin(angle)
            * np.exp(1j * phase),
        ),
        axis=-1,
    )


def initial_memory():

    return memory_spinor(
        np.array(0.0),
        np.array(0.0),
    ).astype(
        np.complex128
    )


# ================================================================
# BALANCED REFERENCE UNITARY
# ================================================================
#
# Ulazna baza:
#
# |older, current, memory>
#
# Izlazna baza:
#
# |current, emitted, memory>
#
# Referentna transformacija cuva unitaran
# prenos memorije i omogucava obe odluke.
#
# Istorijsko ucenje menja ovu transformaciju.
#
# ================================================================

def reference_unitary():

    matrix = np.zeros(
        (DIMENSION, DIMENSION),
        dtype=np.complex128,
    )

    for older in (0, 1):

        for current in (0, 1):

            for emitted in (0, 1):

                angle = (
                    0.23
                    + 0.31 * emitted
                    + 0.17 * current
                )

                phase = (
                    0.29
                    * (1 + current)
                    * (1 + emitted)
                )

                cosine = math.cos(
                    angle
                )

                sine = math.sin(
                    angle
                )

                rotation = np.array(
                    [
                        [
                            cosine,
                            -sine,
                        ],
                        [
                            sine,
                            cosine,
                        ],
                    ],
                    dtype=np.complex128,
                )

                phase_gate = np.diag(
                    [
                        np.exp(
                            -0.5j * phase
                        ),
                        np.exp(
                            0.5j * phase
                        ),
                    ]
                )

                memory_rotation = (
                    phase_gate
                    @ rotation
                )

                sign = (
                    -1.0
                    if older and emitted
                    else 1.0
                )

                input_start = (
                    4 * older
                    + 2 * current
                )

                output_start = (
                    4 * current
                    + 2 * emitted
                )

                matrix[
                    output_start:
                    output_start + 2,
                    input_start:
                    input_start + 2,
                ] = (
                    sign
                    * memory_rotation
                    / math.sqrt(2.0)
                )

    check_unitary(
        matrix
    )

    return matrix


# ================================================================
# HISTORICAL COMPLEX CROSS MOMENT
# ================================================================
#
# C = sum |target> <input|
#
# Ucenje je definisano u kompleksnom prostoru.
#
# Svaki poznati istorijski prelaz ucestvuje
# u izgradnji ciljne unitarne transformacije.
#
# ================================================================

def historical_cross_moment(
    history,
    stop,
    phase_scale,
):

    if stop <= 0:

        raise ValueError(
            "Prazna istorija za ucenje."
        )

    cross = np.zeros(
        (DIMENSION, DIMENSION),
        dtype=np.complex128,
    )

    positions = np.arange(
        N,
        dtype=np.float64,
    )[None, :]

    for start in range(
        0,
        stop,
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            stop,
        )

        older = history.older[
            start:end
        ]

        current = history.current[
            start:end
        ]

        outcome = history.outcomes[
            start:end
        ]

        phase = history.phase[
            start:end
        ]

        after = np.cumsum(
            outcome,
            axis=1,
        )

        before = (
            after - outcome
        )

        source_memory = memory_spinor(
            before,
            positions,
        )

        source_memory[
            :,
            :,
            1,
        ] *= np.exp(
            1j
            * phase_scale
            * phase
        )

        target_memory = memory_spinor(
            after,
            positions + 1.0,
        )

        sign = np.where(
            (
                older * outcome
            ) == 1,
            -1.0,
            1.0,
        )

        target_memory *= (
            sign[:, :, None]
        )

        input_code = (
            2 * older
            + current
        )

        output_code = (
            2 * current
            + outcome
        )

        for source in range(4):

            for target in range(4):

                selected = (
                    (input_code == source)
                    & (output_code == target)
                )

                if not np.any(
                    selected
                ):

                    continue

                left = target_memory[
                    selected
                ]

                right = source_memory[
                    selected
                ]

                block = (
                    left.T
                    @ right.conj()
                )

                cross[
                    2 * target:
                    2 * target + 2,
                    2 * source:
                    2 * source + 2,
                ] += block

    norm = float(
        np.linalg.norm(
            cross,
            ord=2,
        )
    )

    if norm <= EPS:

        raise RuntimeError(
            "Nulti istorijski kompleksni moment."
        )

    return cross / norm


# ================================================================
# COMPLEX UNITARY PROCRUSTES
# ================================================================
#
# M = U_reference + alpha C
#
# M = L Sigma R^H
#
# U_target = L R^H
#
# Polarni faktor daje najblizu unitarnu
# transformaciju u Frobeniusovoj normi.
#
# ================================================================

def learn_target_unitary(
    reference,
    cross,
    strength,
):

    combined = (
        reference
        + strength * cross
    )

    left, singular, right_h = (
        np.linalg.svd(
            combined,
            full_matrices=False,
        )
    )

    if float(
        singular.min()
    ) <= EPS:

        raise RuntimeError(
            "Singularna ciljna transformacija."
        )

    target = (
        left @ right_h
    )

    check_unitary(
        target
    )

    return target


# ================================================================
# RECURSIVE COSINE-SINE DECOMPOSITION
# ================================================================
#
# U =
#
# [L0  0] [ C -S] [R0  0]
# [ 0 L1] [ S  C] [ 0 R1]
#
# Rekurzivna dekompozicija zavrsava se
# blokovima dimenzije 2 x 2.
#
# ================================================================

def recursive_cs_layers(
    blocks,
    depth,
    qubits,
):

    if depth == qubits - 1:

        return [
            (
                "BLOCK",
                depth,
                np.asarray(
                    blocks,
                    dtype=np.complex128,
                ),
            )
        ]

    left_blocks = []
    right_blocks = []
    angles = []

    for block in blocks:

        size = len(block)
        half = size // 2

        (
            (
                left_zero,
                left_one,
            ),
            theta,
            (
                right_zero,
                right_one,
            ),
        ) = cossin(
            block,
            p=half,
            q=half,
            separate=True,
        )

        left_blocks.extend(
            (
                left_zero,
                left_one,
            )
        )

        right_blocks.extend(
            (
                right_zero,
                right_one,
            )
        )

        angles.extend(
            2.0 * theta
        )

    left_layers = recursive_cs_layers(
        left_blocks,
        depth + 1,
        qubits,
    )

    middle_layer = [
        (
            "Y",
            depth,
            np.asarray(
                angles,
                dtype=np.float64,
            ),
        )
    ]

    right_layers = recursive_cs_layers(
        right_blocks,
        depth + 1,
        qubits,
    )

    return (
        left_layers
        + middle_layer
        + right_layers
    )


# ================================================================
# GRAY-CODE MULTIPLEXED ROTATIONS
# ================================================================
#
# Kontrolisane rotacije dekomponuju se
# u elementarne RY/RZ i CX kapije.
#
# Redosled kontrolnih kubita odgovara
# Qiskit little-endian konvenciji.
#
# ================================================================

def gray_code(value):

    return (
        value
        ^ (value >> 1)
    )


def gray_rotation_angles(angles):

    angles = np.asarray(
        angles,
        dtype=np.float64,
    )

    count = len(angles)

    if count == 1:

        return angles.copy()

    if count & (count - 1):

        raise ValueError(
            "Broj uglova mora biti stepen dvojke."
        )

    transformed = np.empty(
        count,
        dtype=np.float64,
    )

    for index in range(count):

        gray = gray_code(
            index
        )

        value = 0.0

        for state in range(count):

            parity = (
                state & gray
            ).bit_count() % 2

            sign = (
                -1.0
                if parity
                else 1.0
            )

            value += (
                sign
                * angles[state]
            )

        transformed[index] = (
            value / count
        )

    return transformed


def append_uniform_rotation(
    circuit,
    axis,
    target,
    controls,
    angles,
):

    controls = list(
        controls
    )

    angles = np.asarray(
        angles,
        dtype=np.float64,
    )

    expected = (
        1 << len(controls)
    )

    if len(angles) != expected:

        raise ValueError(
            "Neispravan broj kontrolisanih uglova."
        )

    transformed = (
        gray_rotation_angles(
            angles
        )
    )

    count = len(
        transformed
    )

    for index, angle in enumerate(
        transformed
    ):

        if axis == "Y":

            circuit.ry(
                float(angle),
                target,
            )

        elif axis == "Z":

            circuit.rz(
                float(angle),
                target,
            )

        else:

            raise ValueError(
                "Nepoznata osa rotacije."
            )

        if count > 1:

            current = gray_code(
                index
            )

            following = gray_code(
                (index + 1) % count
            )

            difference = (
                current ^ following
            )

            if (
                difference == 0
                or difference & (difference - 1)
            ):

                raise RuntimeError(
                    "Neispravan Gray prelaz."
                )

            control_index = (
                difference.bit_length()
                - 1
            )

            circuit.cx(
                controls[
                    control_index
                ],
                target,
            )


# ================================================================
# PHASE-AWARE SYNTHESIS
# ================================================================
#
# Rezidualne faze ne implementiraju se
# pojedinacno nakon svakog bloka.
#
# Zajednicka faza prenosi se u sledeci blok.
# Razlika faza postaje multiplexed RZ rotacija.
#
# Zavrsna dijagonalna faza sintetizuje se
# tacno, ukljucujuci globalnu fazu.
#
# ================================================================

class PhaseAwareCompiler:

    def __init__(
        self,
        qubits=QUBITS,
    ):

        self.qubits = qubits
        self.dimension = 1 << qubits

    def decompose_blocks(
        self,
        blocks,
        pending,
    ):

        blocks = (
            np.asarray(
                blocks,
                dtype=np.complex128,
            )
            * pending.reshape(
                -1,
                2,
                1,
            )
        )

        alpha = (
            np.angle(
                blocks[:, 1, 0]
            )
            - np.angle(
                blocks[:, 0, 0]
            )
        )

        beta = (
            2.0
            * np.arctan2(
                np.abs(
                    blocks[:, 1, 0]
                ),
                np.abs(
                    blocks[:, 0, 0]
                ),
            )
        )

        cosine = np.cos(
            beta / 2.0
        )

        sine = np.sin(
            beta / 2.0
        )

        phase = np.exp(
            0.5j * alpha
        )

        first = (
            phase
            * cosine
            * blocks[:, 0, 0]
            + phase.conj()
            * sine
            * blocks[:, 1, 0]
        )

        second = (
            -phase
            * sine
            * blocks[:, 0, 1]
            + phase.conj()
            * cosine
            * blocks[:, 1, 1]
        )

        residual = np.angle(
            np.stack(
                (
                    first,
                    second,
                ),
                axis=1,
            ).reshape(-1)
        )

        return (
            alpha,
            beta,
            residual,
        )

    def make_plan(
        self,
        target,
    ):

        layers = recursive_cs_layers(
            [target],
            0,
            self.qubits,
        )

        pending = np.ones(
            self.dimension,
            dtype=np.complex128,
        )

        rotations = []

        residual = None

        for index in range(
            0,
            len(layers),
            2,
        ):

            layer_type, depth, blocks = (
                layers[index]
            )

            if layer_type != "BLOCK":

                raise RuntimeError(
                    "Neispravan redosled CS slojeva."
                )

            alpha, beta, residual = (
                self.decompose_blocks(
                    blocks,
                    pending,
                )
            )

            rotations.append(
                (
                    "Z",
                    self.qubits - 1,
                    alpha,
                )
            )

            rotations.append(
                (
                    "Y",
                    self.qubits - 1,
                    beta,
                )
            )

            if index + 1 < len(layers):

                (
                    layer_type,
                    target_depth,
                    angles,
                ) = layers[index + 1]

                if layer_type != "Y":

                    raise RuntimeError(
                        "Nedostaje centralna CS rotacija."
                    )

                paired = residual.reshape(
                    1 << target_depth,
                    2,
                    -1,
                )

                zero = paired[
                    :,
                    0,
                    :,
                ]

                one = paired[
                    :,
                    1,
                    :,
                ]

                relative = (
                    one - zero
                ).reshape(-1)

                common = (
                    zero + one
                ) / 2.0

                rotations.append(
                    (
                        "Z",
                        target_depth,
                        relative,
                    )
                )

                rotations.append(
                    (
                        "Y",
                        target_depth,
                        angles,
                    )
                )

                pending = np.exp(
                    1j
                    * np.stack(
                        (
                            common,
                            common,
                        ),
                        axis=1,
                    ).reshape(-1)
                )

        if residual is None:

            raise RuntimeError(
                "Nedostaje zavrsna faza."
            )

        return (
            rotations,
            residual,
        )

    def append_diagonal(
        self,
        circuit,
        residual,
    ):

        phases = np.asarray(
            residual,
            dtype=np.float64,
        ).copy()

        for depth in range(
            self.qubits
        ):

            paired = phases.reshape(
                2,
                -1,
            )

            angles = (
                paired[1]
                - paired[0]
            )

            target = (
                self.qubits
                - 1
                - depth
            )

            controls = list(
                range(target)
            )

            append_uniform_rotation(
                circuit,
                "Z",
                target,
                controls,
                angles,
            )

            phases = (
                paired[0]
                + paired[1]
            ) / 2.0

        circuit.global_phase += float(
            phases[0]
        )

    def compile(
        self,
        target,
    ):

        target = np.asarray(
            target,
            dtype=np.complex128,
        )

        if target.shape != (
            self.dimension,
            self.dimension,
        ):

            raise ValueError(
                "Neispravna dimenzija ciljne matrice."
            )

        check_unitary(
            target
        )

        rotations, residual = (
            self.make_plan(
                target
            )
        )

        circuit = QuantumCircuit(
            self.qubits
        )

        self.append_diagonal(
            circuit,
            residual,
        )

        # Plan je izveden sleva nadesno u matricnom
        # proizvodu, pa se kapije dodaju obrnutim
        # redosledom izvrsavanja.

        for axis, depth, angles in reversed(
            rotations
        ):

            target_wire = (
                self.qubits
                - 1
                - depth
            )

            controls = [
                index
                for index in range(
                    self.qubits
                )
                if index != target_wire
            ]

            append_uniform_rotation(
                circuit,
                axis,
                target_wire,
                controls,
                angles,
            )

        # Matrica izvedena iz sintetizovanog
        # Qiskit kola koristi se u predikciji.

        compiled_matrix = (
            Operator(circuit)
            .data.copy()
        )

        check_unitary(
            compiled_matrix
        )

        error = float(
            np.max(
                np.abs(
                    compiled_matrix
                    - target
                )
            )
        )

        # Globalna faza se takodje proverava.

        if (
            not math.isfinite(error)
            or error > SYNTHESIS_TOLERANCE
        ):

            raise RuntimeError(
                "Phase-aware sinteza nije saglasna "
                f"sa ciljnom matricom | {error:.12e}"
            )

        operations = circuit.count_ops()

        rotations_count = (
            int(
                operations.get(
                    "ry",
                    0,
                )
            )
            + int(
                operations.get(
                    "rz",
                    0,
                )
            )
        )

        cnot_count = int(
            operations.get(
                "cx",
                0,
            )
        )

        return CompiledUnitary(
            target=target.copy(),
            matrix=compiled_matrix,
            circuit=circuit,
            error=error,
            rotations=rotations_count,
            cnots=cnot_count,
        )


# ================================================================
# QUANTUM MEMORY INSTRUMENT
# ================================================================
#
# Iz sintetizovane Qiskit matrice izdvajaju se
# dva Krausova operatora za svaki broj.
#
# A_i(0)  broj nije izabran
# A_i(1)  broj je izabran
#
# Istorijska faza deluje na memorijski kubit.
#
# Za binarnu konfiguraciju s:
#
# psi(s) =
#
# A_39(s_39) ... A_1(s_1) |memory>
#
# I(s) = ||psi(s)||^2
#
# ================================================================

def memory_operators(
    compiled,
    older,
    current,
    phase,
    phase_scale,
):

    older = np.asarray(
        older,
        dtype=np.int64,
    )

    current = np.asarray(
        current,
        dtype=np.int64,
    )

    phase = np.asarray(
        phase,
        dtype=np.float64,
    )

    if older.ndim == 1:

        older = older[
            None,
            :,
        ]

        current = current[
            None,
            :,
        ]

        phase = phase[
            None,
            :,
        ]

    matrix = compiled.matrix.reshape(
        4,
        2,
        4,
        2,
    )

    input_code = (
        2 * older
        + current
    )

    output_zero = (
        2 * current
    )

    output_one = (
        2 * current + 1
    )

    zero = matrix[
        output_zero,
        :,
        input_code,
        :,
    ].copy()

    one = matrix[
        output_one,
        :,
        input_code,
        :,
    ].copy()

    expected_shape = (
        older.shape
        + (2, 2)
    )

    if (
        zero.shape != expected_shape
        or one.shape != expected_shape
    ):

        raise RuntimeError(
            "Neispravna dimenzija memorijskih operatora."
        )

    phase_factor = np.exp(
        1j
        * phase_scale
        * phase
    )

    zero[
        ...,
        :,
        1,
    ] *= phase_factor[
        ...,
        None,
    ]

    one[
        ...,
        :,
        1,
    ] *= phase_factor[
        ...,
        None,
    ]

    return (
        zero,
        one,
    )


# ================================================================
# DIRECT QISKIT MEMORY REPLAY
# ================================================================
#
# Nezavisna provera da memorijski operatori
# odgovaraju stvarnom izvrsenju sintetizovanog
# elementarnog Qiskit kola.
#
# ================================================================

def qiskit_memory_replay(
    compiled,
    older,
    current,
    phase,
    phase_scale,
    outcomes,
):

    memory = initial_memory()

    for position in range(
        len(outcomes)
    ):

        input_code = (
            2 * int(older[position])
            + int(current[position])
        )

        output_code = (
            2 * int(current[position])
            + int(outcomes[position])
        )

        data = np.zeros(
            DIMENSION,
            dtype=np.complex128,
        )

        start = 2 * input_code

        data[
            start:start + 2
        ] = memory

        data[start + 1] *= np.exp(
            1j
            * phase_scale
            * phase[position]
        )

        evolved = Statevector(
            data
        ).evolve(
            compiled.circuit
        )

        target = 2 * output_code

        memory = evolved.data[
            target:target + 2
        ].copy()

    return memory


# ================================================================
# EXACT DENSITY-MATRIX NORMALIZATION
# ================================================================
#
# R_i(k) je zbir matrica gustine svih putanja
# kroz prvih i brojeva sa tacno k izbora.
#
# R_i(k) =
#
# A_i(0) R_(i-1)(k) A_i(0)^H
#
# +
#
# A_i(1) R_(i-1)(k-1) A_i(1)^H
#
# Z_7 = Tr(R_39(7))
#
# ================================================================

def density_transfer(
    operator,
    density,
):

    left = (
        operator[:, None, :, :]
        @ density
    )

    right = (
        operator.conj()
        .swapaxes(-1, -2)
    )

    return (
        left
        @ right[:, None, :, :]
    )


def exact_partition(
    zero,
    one,
    cardinality=K,
):

    if zero.ndim == 3:

        zero = zero[
            None,
            :,
            :,
            :,
        ]

        one = one[
            None,
            :,
            :,
            :,
        ]

    batch, size = zero.shape[:2]

    memory = initial_memory()

    initial_density = np.outer(
        memory,
        memory.conj(),
    )

    density = np.zeros(
        (
            batch,
            cardinality + 1,
            2,
            2,
        ),
        dtype=np.complex128,
    )

    density[
        :,
        0,
        :,
        :,
    ] = initial_density

    for position in range(size):

        previous = density

        density = density_transfer(
            zero[:, position],
            previous,
        )

        contribution = density_transfer(
            one[:, position],
            previous[:, :-1],
        )

        density[
            :,
            1:,
            :,
            :,
        ] += contribution

    final_density = density[
        :,
        cardinality,
        :,
        :,
    ]

    trace = np.trace(
        final_density,
        axis1=-2,
        axis2=-1,
    )

    if np.any(
        np.abs(trace.imag)
        > 1.0e-9
        * np.maximum(
            np.abs(trace.real),
            1.0e-30,
        )
    ):

        raise RuntimeError(
            "Particiona funkcija nije realna."
        )

    result = trace.real.copy()

    if (
        np.any(result <= 0.0)
        or not np.all(
            np.isfinite(result)
        )
    ):

        raise RuntimeError(
            "Neispravna particiona funkcija."
        )

    return result


# ================================================================
# OBSERVED QUANTUM PATH
# ================================================================

def observed_memory(
    zero,
    one,
    outcomes,
):

    if zero.ndim == 3:

        zero = zero[
            None,
            :,
            :,
            :,
        ]

        one = one[
            None,
            :,
            :,
            :,
        ]

    outcomes = np.asarray(
        outcomes,
        dtype=np.int64,
    )

    if outcomes.ndim == 1:

        outcomes = outcomes[
            None,
            :,
        ]

    batch, size = outcomes.shape

    memory = np.broadcast_to(
        initial_memory(),
        (batch, 2),
    ).copy()

    for position in range(size):

        selected = outcomes[
            :,
            position,
        ].astype(
            bool
        )

        operators = np.where(
            selected[:, None, None],
            one[:, position],
            zero[:, position],
        )

        memory = np.einsum(
            "bij,bj->bi",
            operators,
            memory,
            optimize=False,
        )

    return memory


def observed_intensity(
    zero,
    one,
    outcomes,
):

    memory = observed_memory(
        zero,
        one,
        outcomes,
    )

    return np.sum(
        np.abs(memory) ** 2,
        axis=1,
    )


def negative_log_likelihood(
    zero,
    one,
    outcomes,
):

    partition = exact_partition(
        zero,
        one,
    )

    observed = observed_intensity(
        zero,
        one,
        outcomes,
    )

    if np.any(
        observed <= 0.0
    ):

        raise RuntimeError(
            "Nulta verovatnoca posmatranog ishoda."
        )

    losses = (
        np.log(partition)
        - np.log(observed)
    )

    if not np.all(
        np.isfinite(losses)
    ):

        raise RuntimeError(
            "Neispravan NLL."
        )

    if np.any(
        losses < -1.0e-9
    ):

        raise RuntimeError(
            "Verovatnoca prelazi jedan."
        )

    return losses


# ================================================================
# CHRONOLOGICAL EVALUATION
# ================================================================

def evaluate_period(
    history,
    compiled,
    start,
    stop,
    phase_scale,
):

    total_loss = 0.0
    total_count = 0

    for left in range(
        start,
        stop,
        BATCH_SIZE,
    ):

        right = min(
            left + BATCH_SIZE,
            stop,
        )

        zero, one = memory_operators(
            compiled,
            history.older[
                left:right
            ],
            history.current[
                left:right
            ],
            history.phase[
                left:right
            ],
            phase_scale,
        )

        losses = negative_log_likelihood(
            zero,
            one,
            history.outcomes[
                left:right
            ],
        )

        total_loss += float(
            losses.sum()
        )

        total_count += len(
            losses
        )

    if total_count != stop - start:

        raise RuntimeError(
            "Neispravan broj evaluacionih prelaza."
        )

    return (
        total_loss / total_count
    )


def select_parameters(
    history,
    reference,
    compiler,
    train_end,
    validation_end,
):

    best = None

    for phase_scale in PHASE_SCALES:

        cross = historical_cross_moment(
            history,
            train_end,
            phase_scale,
        )

        for strength in LEARNING_STRENGTHS:

            target = learn_target_unitary(
                reference,
                cross,
                strength,
            )

            compiled = compiler.compile(
                target
            )

            loss = evaluate_period(
                history,
                compiled,
                train_end,
                validation_end,
                phase_scale,
            )

            if DETAILS:

                print(
                    f"A {strength:.5f} | "
                    f"PHASE {phase_scale:.4f} | "
                    f"NLL {loss:.10f}"
                )

            if (
                best is None
                or loss < best.validation_nll
            ):

                best = Calibration(
                    strength=float(
                        strength
                    ),
                    phase_scale=float(
                        phase_scale
                    ),
                    validation_nll=float(
                        loss
                    ),
                )

    if best is None:

        raise RuntimeError(
            "Validacija nije izabrala parametre."
        )

    return best


# ================================================================
# EXACT MEET-IN-THE-MIDDLE
# ================================================================
#
# Brojevi 1-19 formiraju levi deo.
# Brojevi 20-39 formiraju desni deo.
#
# Levi deo cuva zavrsni memorijski spinor.
#
# Desni deo cuva pozitivni operator:
#
# H_R = B_R^H B_R
#
# Za svaku kombinaciju L i R:
#
# I(L,R) = psi_L^H H_R psi_L
#
# Sve kombinacije 7/39 pregledaju se tacno jednom.
#
# ================================================================

def subset_bitsets(
    start,
    size,
    cardinality,
):

    if cardinality == 0:

        return np.zeros(
            1,
            dtype=np.uint64,
        )

    indices = np.asarray(
        list(
            combinations(
                range(
                    start,
                    start + size,
                ),
                cardinality,
            )
        ),
        dtype=np.int64,
    )

    if indices.size == 0:

        return np.empty(
            0,
            dtype=np.uint64,
        )

    indices = indices.reshape(
        -1,
        cardinality,
    )

    bits = (
        np.uint64(1)
        << indices.astype(
            np.uint64
        )
    )

    return np.bitwise_or.reduce(
        bits,
        axis=1,
    )


def subset_contains(
    bitsets,
    position,
):

    return (
        bitsets
        & (
            np.uint64(1)
            << np.uint64(position)
        )
    ) != 0


def left_memory_table(
    zero,
    one,
    bitsets,
    stop,
):

    count = len(bitsets)

    memory = np.broadcast_to(
        initial_memory(),
        (count, 2),
    ).copy()

    for position in range(stop):

        selected = subset_contains(
            bitsets,
            position,
        )

        operators = np.where(
            selected[:, None, None],
            one[position],
            zero[position],
        )

        memory = np.einsum(
            "bij,bj->bi",
            operators,
            memory,
            optimize=False,
        )

    return memory


def right_effect_table(
    zero,
    one,
    bitsets,
    start,
    stop,
):

    count = len(bitsets)

    product = np.broadcast_to(
        np.eye(
            2,
            dtype=np.complex128,
        ),
        (count, 2, 2),
    ).copy()

    for position in range(
        start,
        stop,
    ):

        selected = subset_contains(
            bitsets,
            position,
        )

        operators = np.where(
            selected[:, None, None],
            one[position],
            zero[position],
        )

        product = np.einsum(
            "bij,bjk->bik",
            operators,
            product,
            optimize=False,
        )

    effect = np.einsum(
        "bji,bjk->bik",
        product.conj(),
        product,
        optimize=False,
    )

    return effect


def allowed_bitsets(
    bitsets,
    max_run=MAX_RUN,
):

    consecutive = bitsets.copy()

    for shift in range(
        1,
        max_run + 1,
    ):

        consecutive &= (
            bitsets
            >> np.uint64(shift)
        )

    return consecutive == 0


def decode_bitset(
    bitset,
    size=N,
):

    bitset = int(
        bitset
    )

    return tuple(
        position + 1
        for position in range(size)
        if bitset & (1 << position)
    )


def update_maximum(
    old_score,
    old_values,
    new_score,
    new_values,
):

    if new_score > old_score:

        return (
            new_score,
            new_values,
        )

    if (
        new_score == old_score
        and (
            old_values is None
            or new_values < old_values
        )
    ):

        return (
            new_score,
            new_values,
        )

    return (
        old_score,
        old_values,
    )


def exact_memory_map(
    zero,
    one,
    cardinality=K,
    split=LEFT_SIZE,
    max_run=MAX_RUN,
):

    size = len(zero)

    best_score = -math.inf
    best_values = None

    free_score = -math.inf
    free_values = None

    inspected = 0
    admissible = 0

    partition_parts = []

    for left_count in range(
        cardinality + 1
    ):

        right_count = (
            cardinality
            - left_count
        )

        if (
            left_count > split
            or right_count > size - split
        ):

            continue

        left_bits = subset_bitsets(
            0,
            split,
            left_count,
        )

        right_bits = subset_bitsets(
            split,
            size - split,
            right_count,
        )

        left_memory = left_memory_table(
            zero,
            one,
            left_bits,
            split,
        )

        right_effect = right_effect_table(
            zero,
            one,
            right_bits,
            split,
            size,
        )

        h00 = right_effect[
            :,
            0,
            0,
        ].real

        h11 = right_effect[
            :,
            1,
            1,
        ].real

        h01 = right_effect[
            :,
            0,
            1,
        ]

        block_size = max(
            1,
            MAP_BATCH_PAIRS
            // len(right_bits),
        )

        for start in range(
            0,
            len(left_bits),
            block_size,
        ):

            stop = min(
                start + block_size,
                len(left_bits),
            )

            a = left_memory[
                start:stop,
                0,
            ]

            b = left_memory[
                start:stop,
                1,
            ]

            aa = np.abs(a) ** 2
            bb = np.abs(b) ** 2

            cross = (
                np.conjugate(a)
                * b
            )

            intensity = (
                aa[:, None]
                * h00[None, :]
                + bb[:, None]
                * h11[None, :]
                + 2.0
                * np.real(
                    cross[:, None]
                    * h01[None, :]
                )
            )

            if not np.all(
                np.isfinite(intensity)
            ):

                raise RuntimeError(
                    "Neispravan intenzitet kvantne memorije."
                )

            peak = float(
                np.max(
                    np.abs(intensity)
                )
            )

            if float(
                intensity.min()
            ) < -1.0e-10 * max(
                peak,
                1.0e-300,
            ):

                raise RuntimeError(
                    "Negativan kvantni intenzitet."
                )

            intensity = np.maximum(
                intensity,
                0.0,
            )

            inspected += (
                intensity.size
            )

            partition_parts.append(
                float(
                    intensity.sum(
                        dtype=np.float64
                    )
                )
            )

            combined_bits = (
                left_bits[
                    start:stop,
                    None,
                ]
                | right_bits[
                    None,
                    :,
                ]
            )

            free_index = int(
                np.argmax(
                    intensity
                )
            )

            free_row, free_column = (
                np.unravel_index(
                    free_index,
                    intensity.shape,
                )
            )

            local_free_score = float(
                intensity[
                    free_row,
                    free_column,
                ]
            )

            local_free_values = decode_bitset(
                combined_bits[
                    free_row,
                    free_column,
                ],
                size,
            )

            free_score, free_values = (
                update_maximum(
                    free_score,
                    free_values,
                    local_free_score,
                    local_free_values,
                )
            )

            allowed = allowed_bitsets(
                combined_bits,
                max_run,
            )

            admissible += int(
                np.count_nonzero(
                    allowed
                )
            )

            if not np.any(
                allowed
            ):

                continue

            intensity[
                ~allowed
            ] = -np.inf

            index = int(
                np.argmax(
                    intensity
                )
            )

            row, column = (
                np.unravel_index(
                    index,
                    intensity.shape,
                )
            )

            local_score = float(
                intensity[
                    row,
                    column,
                ]
            )

            local_values = decode_bitset(
                combined_bits[
                    row,
                    column,
                ],
                size,
            )

            best_score, best_values = (
                update_maximum(
                    best_score,
                    best_values,
                    local_score,
                    local_values,
                )
            )

    expected = math.comb(
        size,
        cardinality,
    )

    if inspected != expected:

        raise RuntimeError(
            "MAP nije obuhvatio sve kombinacije."
        )

    if (
        best_values is None
        or free_values is None
    ):

        raise RuntimeError(
            "Nije pronadjen globalni maksimum."
        )

    if best_score <= 0.0:

        raise RuntimeError(
            "Nulti maksimalni intenzitet."
        )

    return MapResult(
        values=best_values,
        intensity=best_score,
        unrestricted=free_values,
        unrestricted_intensity=free_score,
        partition=math.fsum(
            partition_parts
        ),
        inspected=inspected,
        admissible=admissible,
    )


# ================================================================
# INTERNAL MATHEMATICAL CHECKS
# ================================================================

def check_gray_rotations():

    for axis in (
        "Y",
        "Z",
    ):

        for target in range(
            QUBITS
        ):

            controls = [
                q
                for q in range(QUBITS)
                if q != target
            ]

            angles = np.array(
                [
                    0.18,
                    -0.37,
                    0.91,
                    -1.13,
                ],
                dtype=np.float64,
            )

            circuit = QuantumCircuit(
                QUBITS
            )

            append_uniform_rotation(
                circuit,
                axis,
                target,
                controls,
                angles,
            )

            actual = Operator(
                circuit
            ).data

            expected = np.zeros(
                (
                    DIMENSION,
                    DIMENSION,
                ),
                dtype=np.complex128,
            )

            for base in range(
                DIMENSION
            ):

                if base & (
                    1 << target
                ):

                    continue

                control_value = 0

                for index, wire in enumerate(
                    controls
                ):

                    control_value |= (
                        (
                            base >> wire
                        ) & 1
                    ) << index

                angle = angles[
                    control_value
                ]

                pair = [
                    base,
                    base | (1 << target),
                ]

                if axis == "Y":

                    c = math.cos(
                        angle / 2.0
                    )

                    s = math.sin(
                        angle / 2.0
                    )

                    block = np.array(
                        [
                            [c, -s],
                            [s, c],
                        ],
                        dtype=np.complex128,
                    )

                else:

                    block = np.diag(
                        [
                            np.exp(
                                -0.5j
                                * angle
                            ),
                            np.exp(
                                0.5j
                                * angle
                            ),
                        ]
                    )

                expected[
                    np.ix_(
                        pair,
                        pair,
                    )
                ] = block

            if not np.allclose(
                actual,
                expected,
                atol=1.0e-10,
                rtol=1.0e-10,
            ):

                raise RuntimeError(
                    "Neispravna Gray-code rotacija."
                )


def check_compiler():

    compiler = PhaseAwareCompiler()

    reference = reference_unitary()

    compiler.compile(
        reference
    )

    identity = np.eye(
        DIMENSION,
        dtype=np.complex128,
    )

    compiler.compile(
        identity
    )

    diagonal = np.diag(
        np.exp(
            1j
            * np.linspace(
                -1.1,
                1.3,
                DIMENSION,
            )
        )
    )

    compiler.compile(
        diagonal
    )

    index = np.arange(
        DIMENSION,
        dtype=np.float64,
    )

    fourier = np.exp(
        2j
        * math.pi
        * np.outer(
            index,
            index,
        )
        / DIMENSION
    ) / math.sqrt(
        DIMENSION
    )

    compiler.compile(
        fourier
    )


def check_reference_distribution():

    compiler = PhaseAwareCompiler()

    reference = reference_unitary()

    compiled = compiler.compile(
        reference
    )

    older = np.zeros(
        N,
        dtype=np.int64,
    )

    current = np.zeros_like(
        older
    )

    older[
        [1, 3, 5, 7, 9, 11, 13]
    ] = 1

    current[
        [0, 4, 8, 12, 16, 20, 24]
    ] = 1

    phase = np.linspace(
        -0.8,
        0.9,
        N,
    )

    zero, one = memory_operators(
        compiled,
        older,
        current,
        phase,
        0.75,
    )

    partition = float(
        exact_partition(
            zero,
            one,
        )[0]
    )

    expected = (
        TOTAL_COMBINATIONS
        * (0.5 ** N)
    )

    if not math.isclose(
        partition,
        expected,
        rel_tol=1.0e-9,
        abs_tol=1.0e-15,
    ):

        raise RuntimeError(
            "Neispravna referentna normalizacija."
        )


def check_small_memory_map():

    size = 13
    cardinality = 7

    compiler = PhaseAwareCompiler()

    reference = reference_unitary()

    index = np.arange(
        DIMENSION,
        dtype=np.float64,
    )

    diagnostic = (
        np.sin(
            0.37
            * np.outer(
                index + 1,
                index + 2,
            )
        )
        + 1j
        * np.cos(
            0.29
            * np.outer(
                index + 3,
                index + 1,
            )
        )
    )

    diagnostic /= np.linalg.norm(
        diagnostic,
        ord=2,
    )

    target = learn_target_unitary(
        reference,
        diagnostic,
        0.25,
    )

    compiled = compiler.compile(
        target
    )

    older = np.asarray(
        [
            0, 1, 0, 1, 0, 0, 1,
            1, 0, 1, 0, 0, 1,
        ],
        dtype=np.int64,
    )

    current = np.asarray(
        [
            1, 0, 0, 1, 1, 0, 0,
            1, 0, 0, 1, 1, 0,
        ],
        dtype=np.int64,
    )

    phase = np.linspace(
        -0.9,
        0.8,
        size,
    )

    zero, one = memory_operators(
        compiled,
        older,
        current,
        phase,
        0.75,
    )

    zero = zero[0]
    one = one[0]

    result = exact_memory_map(
        zero,
        one,
        cardinality=cardinality,
        split=6,
        max_run=MAX_RUN,
    )

    density_z = float(
        exact_partition(
            zero,
            one,
            cardinality=cardinality,
        )[0]
    )

    brute_values = np.asarray(
        list(
            combinations(
                range(size),
                cardinality,
            )
        ),
        dtype=np.int64,
    )

    selections = np.zeros(
        (
            len(brute_values),
            size,
        ),
        dtype=np.int64,
    )

    selections[
        np.arange(
            len(brute_values)
        )[:, None],
        brute_values,
    ] = 1

    memory = np.broadcast_to(
        initial_memory(),
        (
            len(brute_values),
            2,
        ),
    ).copy()

    for position in range(size):

        selected = selections[
            :,
            position,
        ].astype(
            bool
        )

        operators = np.where(
            selected[:, None, None],
            one[position],
            zero[position],
        )

        memory = np.einsum(
            "bij,bj->bi",
            operators,
            memory,
            optimize=False,
        )

    intensities = np.sum(
        np.abs(memory) ** 2,
        axis=1,
    )

    brute_z = float(
        intensities.sum()
    )

    brute_free = float(
        intensities.max()
    )

    allowed = np.array(
        [
            maximum_run(
                tuple(values)
            ) <= MAX_RUN
            for values in brute_values
        ],
        dtype=bool,
    )

    brute_best = float(
        intensities[
            allowed
        ].max()
    )

    if not math.isclose(
        density_z,
        brute_z,
        rel_tol=1.0e-9,
        abs_tol=1.0e-15,
    ):

        raise RuntimeError(
            "Neispravna normalizacija matrica gustine."
        )

    if not math.isclose(
        result.partition,
        brute_z,
        rel_tol=1.0e-9,
        abs_tol=1.0e-15,
    ):

        raise RuntimeError(
            "Neispravna MITM particiona funkcija."
        )

    if not math.isclose(
        result.unrestricted_intensity,
        brute_free,
        rel_tol=1.0e-9,
        abs_tol=1.0e-15,
    ):

        raise RuntimeError(
            "Neispravan slobodni MAP."
        )

    if not math.isclose(
        result.intensity,
        brute_best,
        rel_tol=1.0e-9,
        abs_tol=1.0e-15,
    ):

        raise RuntimeError(
            "Neispravan ograniceni MAP."
        )


def run_internal_checks():

    if TOTAL_COMBINATIONS != 15380937:

        raise RuntimeError(
            "Neispravan broj kombinacija."
        )

    check_gray_rotations()

    check_compiler()

    check_reference_distribution()

    check_small_memory_map()


# ================================================================
# FINAL PREDICTION
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    binary = encode_draws(
        draws
    )

    history = build_history(
        binary
    )

    transitions = len(
        history.outcomes
    )

    train_end = int(
        transitions
        * TRAIN_RATIO
    )

    validation_end = int(
        transitions
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        1 < train_end
        < validation_end
        < transitions
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    print()
    print(path.name)

    reference = reference_unitary()

    compiler = PhaseAwareCompiler()

    # ------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------

    best = select_parameters(
        history,
        reference,
        compiler,
        train_end,
        validation_end,
    )

    print(
        f"VALIDACIJA | NLL "
        f"{best.validation_nll:.8f}"
    )

    # ------------------------------------------------------------
    # INDEPENDENT TEST
    # ------------------------------------------------------------

    test_cross = historical_cross_moment(
        history,
        validation_end,
        best.phase_scale,
    )

    test_target = learn_target_unitary(
        reference,
        test_cross,
        best.strength,
    )

    test_compiled = compiler.compile(
        test_target
    )

    test_nll = evaluate_period(
        history,
        test_compiled,
        validation_end,
        transitions,
        best.phase_scale,
    )

    print(
        f"TEST       | NLL "
        f"{test_nll:.8f}"
    )

    # ------------------------------------------------------------
    # FINAL LEARNING ON ALL HISTORICAL TRANSITIONS
    # ------------------------------------------------------------

    final_cross = historical_cross_moment(
        history,
        transitions,
        best.phase_scale,
    )

    final_target = learn_target_unitary(
        reference,
        final_cross,
        best.strength,
    )

    final_compiled = compiler.compile(
        final_target
    )

    print(
        f"SINTEZA    | ERR "
        f"{final_compiled.error:.3e}"
    )

    # ------------------------------------------------------------
    # NEXT QUANTUM MEMORY OPERATORS
    # ------------------------------------------------------------

    next_zero, next_one = (
        memory_operators(
            final_compiled,
            history.next_older,
            history.next_current,
            history.next_phase,
            best.phase_scale,
        )
    )

    next_zero = next_zero[0]
    next_one = next_one[0]

    # ------------------------------------------------------------
    # EXACT DENSITY NORMALIZATION
    # ------------------------------------------------------------

    density_partition = float(
        exact_partition(
            next_zero,
            next_one,
        )[0]
    )

    # ------------------------------------------------------------
    # EXACT GLOBAL MAP
    # ------------------------------------------------------------

    result = exact_memory_map(
        next_zero,
        next_one,
        cardinality=K,
        split=LEFT_SIZE,
        max_run=MAX_RUN,
    )

    check_combination(
        result.values,
        enforce_run=True,
    )

    check_combination(
        result.unrestricted,
        enforce_run=False,
    )

    if not math.isclose(
        density_partition,
        result.partition,
        rel_tol=1.0e-8,
        abs_tol=1.0e-25,
    ):

        raise RuntimeError(
            "Matrice gustine i potpuna MAP enumeracija "
            "daju razlicitu normalizaciju."
        )

    if (
        result.intensity
        > result.unrestricted_intensity
        * (1.0 + 1.0e-9)
    ):

        raise RuntimeError(
            "Ograniceni maksimum prelazi slobodni."
        )

    if maximum_run(
        result.unrestricted
    ) <= MAX_RUN:

        if not math.isclose(
            result.intensity,
            result.unrestricted_intensity,
            rel_tol=1.0e-9,
            abs_tol=1.0e-30,
        ):

            raise RuntimeError(
                "Pogresan dozvoljeni maksimum."
            )

    # ------------------------------------------------------------
    # DIRECT QISKIT REPLAY OF NEXT
    # ------------------------------------------------------------

    next_binary = np.zeros(
        N,
        dtype=np.int64,
    )

    selected = (
        np.asarray(
            result.values,
            dtype=np.int64,
        )
        - 1
    )

    next_binary[
        selected
    ] = 1

    replay_memory = (
        qiskit_memory_replay(
            final_compiled,
            history.next_older,
            history.next_current,
            history.next_phase,
            best.phase_scale,
            next_binary,
        )
    )

    replay_intensity = float(
        np.vdot(
            replay_memory,
            replay_memory,
        ).real
    )

    if not math.isclose(
        replay_intensity,
        result.intensity,
        rel_tol=1.0e-8,
        abs_tol=1.0e-30,
    ):

        raise RuntimeError(
            "Direktna Qiskit evolucija i MAP "
            "nemaju isti intenzitet."
        )

    next_log_probability = (
        math.log(result.intensity)
        - math.log(density_partition)
    )

    if next_log_probability > 1.0e-10:

        raise RuntimeError(
            "NEXT verovatnoca prelazi jedan."
        )

    free_log_probability = (
        math.log(
            result.unrestricted_intensity
        )
        - math.log(
            density_partition
        )
    )

    neutral = -math.log(
        TOTAL_COMBINATIONS
    )

    if free_log_probability < neutral - 1.0e-8:

        raise RuntimeError(
            "Maksimum raspodele manji je od proseka."
        )

    if abs(
        free_log_probability - neutral
    ) <= 1.0e-12:

        raise RuntimeError(
            "Degenerisana zavrsna kvantna raspodela."
        )

    print(
        f"NEXT       | "
        f"{format_combination(result.values)}"
    )

    if maximum_run(
        result.unrestricted
    ) > MAX_RUN:

        print(
            "PROVERA    | Slobodni MAP ima "
            "vise od 4 uzastopna broja."
        )

        print(
            f"SLOBODNI   | "
            f"{format_combination(result.unrestricted)}"
        )

    if DETAILS:

        print(
            f"KOLA       | {len(draws)}"
        )

        print(
            f"PRELAZI    | {transitions}"
        )

        print(
            f"ALPHA      | {best.strength:.8f}"
        )

        print(
            f"PHASE      | {best.phase_scale:.8f}"
        )

        print(
            f"ROTACIJE   | {final_compiled.rotations}"
        )

        print(
            f"CNOT       | {final_compiled.cnots}"
        )

        print(
            f"DUBINA     | {final_compiled.circuit.depth()}"
        )

        print(
            f"PROVERENO  | {result.inspected}"
        )

        print(
            f"DOZVOLJENO | {result.admissible}"
        )

        print(
            f"LOG Z      | {math.log(density_partition):.12f}"
        )

        print(
            f"LOG P      | {next_log_probability:.12f}"
        )

        print(
            f"P NEXT     | {math.exp(next_log_probability):.12e}"
        )

    digest = hashlib.sha256(
        draws.tobytes()
    ).hexdigest()

    return PredictionResult(
        filename=path.name,
        digest=digest,
        combination=result.values,
        unitary=final_compiled.matrix.copy(),
        next_zero=next_zero.copy(),
        next_one=next_one.copy(),
        log_probability=next_log_probability,
        calibration=best,
    )


# ================================================================
# DUPLICATE NEXT DIAGNOSTICS
# ================================================================

def inspect_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if (
            first.combination
            != second.combination
        ):

            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.filename)
        print(second.filename)

        if first.digest == second.digest:

            print(
                "Identicni ulazni podaci."
            )

            continue

        unitary_difference = float(
            np.max(
                np.abs(
                    first.unitary
                    - second.unitary
                )
            )
        )

        zero_difference = float(
            np.max(
                np.abs(
                    first.next_zero
                    - second.next_zero
                )
            )
        )

        one_difference = float(
            np.max(
                np.abs(
                    first.next_one
                    - second.next_one
                )
            )
        )

        probability_difference = abs(
            first.log_probability
            - second.log_probability
        )

        if (
            zero_difference <= 1.0e-12
            and one_difference <= 1.0e-12
        ):

            print(
                "Razlicite istorije daju prakticno "
                "iste memorijske operatore."
            )

            print(
                "Potrebna provera degeneracije modela."
            )

        else:

            print(
                "Razliciti kvantni operatori "
                "imaju isti NEXT maksimum."
            )

        print(
            f"DELTA U    | {unitary_difference:.12e}"
        )

        print(
            f"DELTA A0   | {zero_difference:.12e}"
        )

        print(
            f"DELTA A1   | {one_difference:.12e}"
        )

        print(
            f"DELTA LOG P| {probability_difference:.12e}"
        )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 66)

    print(
        "Quantum Gold Phase-Aware Synthesis V1"
    )

    print(
        "Recursive CSD | Residual Phase Propagation"
    )

    print(
        "Qiskit RY RZ CNOT | Coherent Quantum Memory"
    )

    print(
        "Density-Matrix Partition | Exact Global MAP"
    )

    print("=" * 66)

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV fajl nije pronadjen: {path}"
            )

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

    inspect_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Gold Phase-Aware Synthesis V1
Recursive CSD | Residual Phase Propagation
Qiskit RY RZ CNOT | Coherent Quantum Memory
Density-Matrix Partition | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54868186
TEST       | NLL 16.54867004
SINTEZA    | ERR 1.982e-15
NEXT       | 07 12 16 17 24 25 29

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.54829981
TEST       | NLL 16.54790873
SINTEZA    | ERR 7.637e-16
NEXT       | 02 08 09 10 12 21 28

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54744851
TEST       | NLL 16.54281884
SINTEZA    | ERR 1.247e-15
NEXT       | 04 12 15 18 20 21 28

==================================================================
"""



"""
— rekurzivna kosinus-sinus dekompozicija, prenos faza, deljenje kvantnih kapija i optimizacija rotacija.
- generisanje ciljnih unitarnih matrica i sinteza kola.
- nezavisna provera realizovanih transformacija.

Sačuvani rezultati projekta pokazuju za pet kubita uštedu od 61,08% prema QHack kriterijumu troška, uz maksimalnu grešku približno \(7,12\times10^{-9}\).

Najvrednija ideja je Phase-Aware Quantum Circuit Synthesis.
1. Iz istorijskih prelaza učim ciljnu unitarnu transformaciju.
2. Rekurzivnom CS dekompozicijom razlažem je na manje transformacije.
3. Prenosim relativne faze između susednih slojeva.
4. Qiskit realizuje sintetizovano prediktivno kolo.
5. Iz izlaznih amplituda formiram zajedničku raspodelu sedmorki.
Originalni projekat je PennyLane kompajler. Prediktivno učenje uz očuvanje principa fazno precizne sinteze.


Princip rekurzivne kosinus-sinus dekompozicije i prenosa rezidualnih faza između slojeva.

Za NEXT uvodim novu konstrukciju:
- Učenje kompleksne unitarne transformacije iz istorijskih prelaza.
- Sinteza naučene transformacije pomoću elementarnih Qiskit kapija.
- Kvantna memorija koja povezuje odluke o svih 39 brojeva.
- Egzaktna normalizacija raspodele pomoću matrica gustine.
- Egzaktni MAP preko podele prostora kombinacija na dva dela.
Koristim fazno preciznu granu originalnog kompajlera za tri kubita. 


Posebnost ovog modela je koherentna kvantna memorija. 
Svaka odluka o uključivanju ili izostavljanju broja menja kompleksno stanje koje se prenosi na sledeću odluku. 
Tako verovatnoća sedmorke zavisi od cele putanje kroz 39 brojeva.

SINTEZA | ERR prikazuje maksimalnu razliku između naučene unitarne matrice i matrice sintetizovanog Qiskit kola, uključujući globalnu fazu.

Učenje unitarne transformacije je klasično. 
Prediktivni memorijski operatori potiču iz sintetizovanog Qiskit kola. 
Normalizacija i MAP pretraga izvršavaju se klasično.

Pregledao sam matematičku konstrukciju i originalni lokalni kompajler. 
Ugrađene su provere sinteze, normalizacije i maksimuma. 
"""
