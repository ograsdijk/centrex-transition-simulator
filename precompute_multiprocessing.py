from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable

import numpy as np
import numpy.typing as npt
import sympy as smp
from centrex_tlf import couplings, hamiltonian, states, transitions
from tqdm import tqdm

from generate_obe_system import generate_hamiltonian_collapse, generate_system
from generate_transitions import Transition

# Type aliases
SymbolicMatrix = smp.Matrix
CollapseOperatorArray = npt.NDArray[np.complexfloating]
HamiltonianCollapseResult = tuple[
    dict[str, SymbolicMatrix],
    CollapseOperatorArray,
    dict[str, couplings.CouplingFields],
    list[states.CoupledState],
]
SystemResult = tuple[Callable, Callable, list[smp.Symbol | smp.MatrixSymbol], smp.Basic]
PolarizationSystemsDict = dict[str, SystemResult]
PrecomputedTransition = tuple[HamiltonianCollapseResult, PolarizationSystemsDict]


def worker(
    transition: Transition,
    reduced_hamiltonian: hamiltonian.reduced_hamiltonian.ReducedHamiltonianTotal,
) -> PrecomputedTransition:
    POLARIZATIONS = ("σm", "σp", "X", "Y", "Z")
    (
        symbolic_matrices,
        C_array,
        coupling_fields,
        QN_states,
    ) = generate_hamiltonian_collapse(
        transition,
        reduced_hamiltonian,
        branching_threshold=1e-2,
    )
    result_polarization: PolarizationSystemsDict = {}
    for pol in POLARIZATIONS:
        result_polarization[pol] = generate_system(symbolic_matrices, C_array, pol)

    return (
        (symbolic_matrices, C_array, coupling_fields, QN_states),
        result_polarization,
    )


def precompute_transitions(
    transitions_list: list[Transition],
    reduced_hamiltonian: hamiltonian.reduced_hamiltonian.ReducedHamiltonianTotal,
    n_jobs: int = 6,
    progress_display: bool = True,
) -> dict[transitions.OpticalTransition, PrecomputedTransition]:
    systems: dict[transitions.OpticalTransition, PrecomputedTransition] = {}
    futures_map = {}
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        for transition in transitions_list:
            fut = executor.submit(worker, transition, reduced_hamiltonian)
            futures_map[fut] = transition

        iterator = as_completed(futures_map)
        if progress_display:
            iterator = tqdm(
                iterable=iterator,
                total=len(futures_map),
                desc="Precomputing transitions",
            )

        for fut in iterator:
            transition = futures_map[fut]
            ham, sys = fut.result()
            systems[transition.transition] = (ham, sys)
    return systems
