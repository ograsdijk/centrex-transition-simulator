"""Optical Bloch Equation (OBE) system generation and simulation.

This module provides functions to:
- Extract relevant states and Hamiltonians for optical transitions
- Generate coupling matrices for different polarizations
- Construct symbolic Lindblad master equations
- Solve the OBE for molecular beam fluorescence simulations

Typical usage:
    >>> from generate_obe_system import generate_system, solve_obe
    >>> symbolic_matrices, C_array, coupling_matrices, QN = generate_system(transition, hamiltonian)
    >>> result = solve_obe(transition, hamiltonian, "Z", power=0.1, detuning=0.0, beamsize=2.0, velocity=200.0)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import sympy as smp
from centrex_tlf import constants, couplings, lindblad, states, transitions, utils
from centrex_tlf.hamiltonian import reduced_hamiltonian
from scipy.integrate import solve_ivp

from generate_transitions import Transition

# Type aliases for clarity
SymbolicMatrix = smp.Matrix
CollapseOperatorArray = npt.NDArray[np.complexfloating[Any, Any]]
DiagonalHamiltonian = npt.NDArray[np.complex128]
ReducedHamiltonian = reduced_hamiltonian.ReducedHamiltonianTotal
StateList = list[states.CoupledState]

# Standard polarizations for coupling calculations
STANDARD_POLARIZATIONS = [
    couplings.polarization_σm,
    couplings.polarization_σp,
    couplings.polarization_Z,
    couplings.polarization_X,
    couplings.polarization_Y,
]


@dataclass
class OBESolveResult:
    """Results from solving the optical Bloch equations.

    Attributes:
        time: Array of time points in seconds.
        populations: State populations vs time, shape (n_times, n_states).
        nphotons: Average number of photons scattered per molecule.
        hamiltonian: The symbolic Hamiltonian matrix used.
        gaussian_profile: Gaussian beam intensity profile at each time point.
        states: List of quantum states in the (compacted) basis.
    """

    time: npt.NDArray[np.float64]
    populations: npt.NDArray[np.float64]
    nphotons: float
    hamiltonian: SymbolicMatrix
    gaussian_profile: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    states: StateList
    rabi_rate: float


# =============================================================================
# Helper Functions
# =============================================================================


def _build_diagonal_hamiltonian(
    indices_ground: npt.NDArray[np.intp],
    indices_excited: list[int],
    reduced_ham: ReducedHamiltonian,
) -> DiagonalHamiltonian:
    """Construct diagonal Hamiltonian matrix from state energies."""
    n_ground = len(indices_ground)
    n_excited = len(indices_excited)
    n_total = n_ground + n_excited

    H_diag = np.zeros((n_total, n_total), dtype=np.complex128)

    for idx, idg in enumerate(indices_ground):
        H_diag[idx, idx] = reduced_ham.H_int[idg, idg]

    for idx, ide in enumerate(indices_excited):
        H_diag[n_ground + idx, n_ground + idx] = reduced_ham.H_int[ide, ide]

    return H_diag


def _find_strongest_coupling(
    coupling_matrix: npt.NDArray[np.complex128],
    ground_states: StateList,
    excited_states: StateList,
) -> tuple[states.CoupledState, states.CoupledState, float]:
    """Find ground-excited state pair with strongest coupling."""
    abs_coupling = np.abs(coupling_matrix)
    max_idx_flat = abs_coupling.argmax()
    max_idx_2d = np.unravel_index(max_idx_flat, abs_coupling.shape)
    max_value = float(abs_coupling.max())

    n_ground = len(ground_states)
    ground_main = ground_states[max_idx_2d[0]]
    excited_main = excited_states[max_idx_2d[1] - n_ground]

    return ground_main, excited_main, max_value


def _apply_state_compaction(
    H_symbolic: SymbolicMatrix,
    all_states: StateList,
    qn_compact: list[states.QuantumSelector] | None,
) -> tuple[SymbolicMatrix, StateList]:
    """Apply state compaction to Hamiltonian and state list."""
    QN_compact = copy.deepcopy(all_states)
    H_compact = H_symbolic

    if qn_compact is not None:
        for qnc in qn_compact:
            indices = states.get_indices_quantumnumbers(qnc, QN_compact)
            QN_compact = states.compact_QN_coupled_indices(QN_compact, indices)
            H_compact = lindblad.compact_symbolic_hamiltonian_indices(
                H_compact, indices
            )

    return H_compact, QN_compact


def _compact_state_list(
    all_states: StateList,
    qn_compact: list[states.QuantumSelector] | None,
) -> StateList:
    """Apply state compaction to state list only (no Hamiltonian)."""
    QN_compact = copy.deepcopy(all_states)

    if qn_compact is not None:
        for qnc in qn_compact:
            indices = states.get_indices_quantumnumbers(qnc, QN_compact)
            QN_compact = states.compact_QN_coupled_indices(QN_compact, indices)

    return QN_compact


def _compute_beam_parameters(
    beamsize_mm: float,
    velocity_ms: float,
) -> tuple[float, float, float, tuple[float, float]]:
    """Compute beam and timing parameters.

    Args:
        beamsize_mm: Laser beam diameter (1/e² width) in mm.
        velocity_ms: Molecular beam velocity in m/s.

    Returns:
        Tuple of (beam_1sigma_m, t_center, sigma_t, t_span).
    """
    beam_1sigma = np.sqrt(2) * beamsize_mm / 4 * 1e-3  # 1/e² diameter to 1σ in meters
    t_center = 4 * beam_1sigma / velocity_ms
    sigma_t = beam_1sigma / velocity_ms
    t_span = (0.0, 8 * beam_1sigma / velocity_ms)
    return beam_1sigma, t_center, sigma_t, t_span


# =============================================================================
# State and Hamiltonian Extraction
# =============================================================================


def extract_states_hamiltonian(
    transition: Transition,
    reduced_ham: ReducedHamiltonian,
    branching_include: float = 1e-2,
) -> tuple[
    list[states.CoupledState],
    list[states.CoupledState],
    list[states.CoupledState],
    DiagonalHamiltonian,
]:
    """Extract relevant states and diagonal Hamiltonian for a transition.

    Given an optical transition, this function identifies the ground and excited
    states involved, filters by branching ratio, and constructs a diagonal
    Hamiltonian matrix containing the relevant energy levels.

    Args:
        transition: The optical transition containing ground/excited state information
            and branching ratios.
        reduced_ham: The full reduced Hamiltonian containing all states and energies.
        branching_include: Minimum branching ratio threshold for including additional
            J levels beyond the main transition. States with branching ratio below
            this value are excluded. Defaults to 1e-2 (1%).

    Returns:
        A tuple containing:
            - ground_states_coupled: Ground states directly involved in the transition
            - ground_states: All ground states (including decay destinations)
            - excited_states: Excited states involved in the transition
            - H_diag: Diagonal Hamiltonian matrix (n×n complex) with energies

    Raises:
        ValueError: If transition.branching is None.
    """
    if transition.branching is None:
        raise ValueError("Transition must have branching ratios defined")

    # Find indices of excited states in the full Hamiltonian
    indices_excited = list(
        np.unique([reduced_ham.QN.index(state) for state in transition.excited_states])
    )

    # Determine which J levels to include based on branching ratios
    J_include = [
        J
        for J, br in transition.branching.items()
        if br > branching_include and transition.transition.J_ground != J
    ] + [transition.transition.J_ground]

    # Select ground states by J quantum number
    qn_select = states.QuantumSelector(J=J_include, electronic=states.ElectronicState.X)
    indices_ground = qn_select.get_indices(reduced_ham.QN)

    # Build state lists
    ground_states_coupled = [
        reduced_ham.QN[i]
        for i in np.unique(
            [reduced_ham.QN.index(state) for state in transition.ground_states]
        )
    ]
    ground_states: StateList = [reduced_ham.QN[i] for i in indices_ground]
    excited_states: StateList = [reduced_ham.QN[i] for i in indices_excited]

    # Build diagonal Hamiltonian using helper
    H_diag = _build_diagonal_hamiltonian(indices_ground, indices_excited, reduced_ham)

    return (ground_states_coupled, ground_states, excited_states, H_diag)


# =============================================================================
# Coupling Matrix Generation
# =============================================================================


# =============================================================================
# Coupling Matrix Generation
# =============================================================================


def generate_couplings(
    ground_states_coupled: StateList,
    ground_states: StateList,
    excited_states: StateList,
) -> dict[str, couplings.CouplingFields]:
    """Generate coupling matrices for all standard polarizations.

    Computes the electric dipole coupling matrices between ground and excited
    states for σ⁻, σ⁺, Z (π), X, and Y polarizations. For each polarization,
    identifies the strongest coupling element.

    Args:
        ground_states_coupled: Ground states that have non-zero coupling to
            excited states (subset used for matrix generation).
        ground_states: Full list of ground states in the basis.
        excited_states: List of excited states in the basis.

    Returns:
        Dictionary mapping polarization name to CouplingFields object containing:
            - The main (strongest) ground-excited state pair
            - The maximum coupling strength
            - The full coupling matrix
    """
    all_states = ground_states + excited_states
    result: dict[str, couplings.CouplingFields] = {}

    for pol in STANDARD_POLARIZATIONS:
        coupling_matrix = couplings.generate_coupling_matrix(
            all_states,
            ground_states_coupled,
            excited_states,
            pol_vec=pol.vector,
            reduced=False,
        )

        ground_main, excited_main, max_value = _find_strongest_coupling(
            coupling_matrix, ground_states, excited_states
        )

        coupling_field = couplings.CouplingField(
            polarization=pol,  # type: ignore[arg-type]
            field=coupling_matrix,
        )
        result[pol.name] = couplings.CouplingFields(
            ground_main,
            excited_main,
            max_value,
            ground_states,
            excited_states,
            [coupling_field],
        )

    return result


# =============================================================================
# Symbolic Lindblad Equation Generation
# =============================================================================


def generate_system_of_equations_symbolic(
    hamiltonian: smp.Matrix,
    C_array: npt.NDArray[np.floating | np.complexfloating],  # 3D array
    fast: bool = False,
    split_output: bool = False,
) -> smp.Matrix | tuple[smp.Matrix, smp.Matrix]:
    """Generate symbolic system of differential equations from Lindblad master equation.

    Constructs the symbolic representation of the Lindblad master equation:
        dρ/dt = -i[H, ρ] + Σᵢ(CᵢρCᵢ† - ½{Cᵢ†Cᵢ, ρ})

    where H is the Hamiltonian (symbolic matrix), ρ is the density matrix (symbolic),
    and Cᵢ are Lindblad operators (numerical collapse operators).

    This function generates a symbolic matrix equation representing the time evolution
    of each density matrix element ρᵢⱼ. The result can be converted to numerical code
    for efficient ODE solving.

    Args:
        hamiltonian: Symbolic Hamiltonian matrix (n_states × n_states) containing
            sympy symbols for time-dependent parameters (e.g., laser detunings,
            Rabi frequencies). Typically contains Complex symbols for coupling
            strengths and Real symbols for energies.
        C_array: Array of Lindblad/collapse operators with shape (n_operators,
            n_states, n_states). Each C_array[i] represents a decay channel or
            decoherence process. Can be real or complex; will be converted to
            complex128 if real.
        fast: If True, uses sparse matrix multiplication optimization that only
            processes non-zero elements. Significant speedup for sparse collapse
            operators (e.g., spontaneous decay between specific states). Default False.
        split_output: If True, returns Hamiltonian and Lindblad contributions
            separately as a tuple. If False, returns combined system. Default False.

    Returns:
        If split_output=False:
            Symbolic matrix (n_states × n_states) representing dρ/dt with elements
            as symbolic expressions in terms of density matrix elements ρᵢⱼ and
            Hamiltonian parameters.
        If split_output=True:
            Tuple of two matrices:
                - hamiltonian_term: -i[H, ρ] contribution
                - lindblad_term: Combined Lindblad dissipation and decay terms

    Notes:
        - The fast mode assumes sparse C matrices and only processes non-zero entries
        - For dense C matrices or when most elements are non-zero, fast=False is better
        - The symbolic output can be lambdified for numerical integration
        - Typical use: generate symbolic equations once, then solve numerically many times
        - Memory usage scales as O(n_states²) for symbolic expressions

    Raises:
        ValueError: If hamiltonian is not square or C_array dimensions incompatible.

    Example:
        >>> import sympy as smp
        >>> import numpy as np
        >>>
        >>> # Create 2-level system
        >>> n = 2
        >>> Omega = smp.Symbol("Omega", complex=True)  # Rabi frequency
        >>> delta = smp.Symbol("delta", real=True)      # Detuning
        >>>
        >>> # Hamiltonian for driven 2-level system
        >>> H = smp.Matrix([[0, Omega/2], [smp.conjugate(Omega)/2, delta]])
        >>>
        >>> # Spontaneous decay operator |g⟩⟨e|
        >>> Gamma = 1.0  # Decay rate
        >>> C_decay = np.array([[[0, np.sqrt(Gamma)], [0, 0]]])
        >>>
        >>> # Generate equations
        >>> system = generate_system_of_equations_symbolic(H, C_decay, fast=True)
        >>>
        >>> # system now contains symbolic dρ/dt = f(ρ, Omega, delta)
        >>> # Can be lambdified for numerical integration:
        >>> from sympy.utilities.lambdify import lambdify
        >>> rho_symbols = [smp.Symbol(f"rho_{i}_{j}") for i in range(n) for j in range(n)]
        >>> f_numeric = lambdify([rho_symbols, Omega, delta], system, "numpy")
    """
    # Extract system size from Hamiltonian dimensions
    n_states: int = hamiltonian.shape[0]

    # Generate symbolic density matrix with elements ρᵢⱼ as sympy symbols
    density_matrix = smp.MatrixSymbol("ρ", n_states, n_states)

    # Ensure collapse operators are complex-valued for proper conjugation
    if not np.iscomplexobj(C_array):
        C_array = C_array.astype(np.complex128)

    # Compute conjugate transpose of all collapse operators: Cᵢ†
    # einsum("ijk->ikj") transposes the last two dimensions for each operator
    C_conj_array: npt.NDArray[np.complexfloating] = np.einsum(
        "ijk->ikj",
        C_array.conj(),  # type: ignore[arg-type]
    )

    # Initialize accumulator for dissipation term: Σᵢ CᵢρCᵢ†
    dissipation_sum: smp.Matrix = smp.zeros(n_states, n_states)

    if fast:
        # Sparse optimization: only compute non-zero contributions
        # Significant speedup when collapse operators are sparse (typical for decay)
        for C, C_conj in zip(C_array, C_conj_array):
            # Get indices of non-zero elements: nonzero returns tuple of (row_indices, col_indices)
            nonzero_C = np.nonzero(C)
            nonzero_C_conj = np.nonzero(C_conj)

            # Only process if both operators have non-zero elements
            if len(nonzero_C[0]) > 0 and len(nonzero_C_conj[0]) > 0:
                # For sparse operators (e.g., |g⟩⟨e|), typically only one non-zero element
                # nonzero_C[0][0] is row index, nonzero_C[1][0] is column index
                # density_matrix indexing returns a MatrixElement directly (no [0] needed)
                value = (
                    C[nonzero_C][0]  # Get first non-zero value from C
                    * C_conj[nonzero_C_conj][0]  # Get first non-zero value from C†
                    * density_matrix[int(nonzero_C[1][0]), int(nonzero_C_conj[0][0])]
                )
                dissipation_sum[int(nonzero_C[0][0]), int(nonzero_C_conj[1][0])] += (
                    value
                )
    else:
        # Standard computation: Σᵢ CᵢρCᵢ† for all operators
        # Use full matrix multiplication (more general but slower)
        for idx in range(C_array.shape[0]):
            dissipation_sum += C_array[idx] @ density_matrix @ C_conj_array[idx]

    # Precompute Σᵢ Cᵢ†Cᵢ for anticommutator term: -½{Cᵢ†Cᵢ, ρ}
    # einsum("ijk,ikl") efficiently computes the sum of Cᵢ†Cᵢ for all i
    C_dagger_C_sum: npt.NDArray[np.complexfloating] = np.einsum(
        "ijk,ikl",
        C_conj_array,  # type: ignore[arg-type]
        C_array,  # type: ignore[arg-type]
    )

    # Anticommutator term: -½{Cᵢ†Cᵢ, ρ} = -½(Cᵢ†Cᵢ·ρ + ρ·Cᵢ†Cᵢ)
    anticommutator_term = -0.5 * (
        C_dagger_C_sum @ density_matrix + density_matrix @ C_dagger_C_sum
    )

    # Compute Hamiltonian contribution: -i[H, ρ] = -i(Hρ - ρH)
    # This is the coherent (unitary) evolution part
    hamiltonian_term: smp.Matrix = -1j * (
        hamiltonian @ density_matrix - density_matrix @ hamiltonian
    )

    if split_output:
        # Return coherent and dissipative parts separately
        lindblad_dissipation = dissipation_sum + anticommutator_term
        return hamiltonian_term, lindblad_dissipation
    else:
        # Return complete Lindblad equation: dρ/dt = -i[H,ρ] + Σᵢ(CᵢρCᵢ† - ½{Cᵢ†Cᵢ,ρ})
        system: smp.Matrix = smp.zeros(n_states, n_states)
        system += dissipation_sum + anticommutator_term + hamiltonian_term
        return system


# =============================================================================
# System Generation
# =============================================================================


def generate_hamiltonian_collapse(
    transition: Transition,
    reduced_ham: ReducedHamiltonian,
    branching_threshold: float = 1e-2,
) -> tuple[
    dict[str, SymbolicMatrix],
    CollapseOperatorArray,
    dict[str, couplings.CouplingFields],
    list[states.CoupledState],
]:
    """Generate the complete OBE system for a given transition.

    Constructs symbolic Hamiltonians for each polarization and the collapse
    operator array for spontaneous decay. The Hamiltonians are in the rotating
    wave approximation (RWA) with symbolic Rabi frequency (Ω) and detuning (δ).

    Args:
        transition: The optical transition to simulate.
        reduced_ham: The full reduced Hamiltonian of the system.
        branching_threshold: Minimum branching ratio for state compaction.
            J levels with branching below this are compacted. Defaults to 1e-2.

    Returns:
        A tuple containing:
            - symbolic_matrices: Dict mapping polarization name to symbolic
              Hamiltonian matrix (contains symbols Ω for Rabi frequency and
              δ for detuning)
            - C_array: Array of collapse operators for spontaneous decay
            - coupling_matrices: Dict mapping polarization name to CouplingFields
            - QN_compact: List of compacted quantum states

    Raises:
        ValueError: If transition.branching is None.
    """
    if transition.branching is None:
        raise ValueError("Transition must have branching ratios defined")

    (ground_states_coupled, ground_states, excited_states, H_diag) = (
        extract_states_hamiltonian(transition, reduced_ham)
    )
    coupling_matrices = generate_couplings(
        ground_states_coupled, ground_states, excited_states
    )

    # Determine J levels to compact (those with significant branching to other Js)
    J_to_compact = [
        J
        for J in transition.branching.keys()
        if J != transition.transition.J_ground
        and transition.branching[J] > branching_threshold
    ]

    qn_compact: list[states.QuantumSelector] | None = None
    if len(J_to_compact) > 0:
        qn_compact = [
            states.QuantumSelector(J=J_to_compact, electronic=states.ElectronicState.X)
        ]

    rabi_symbol = smp.Symbol("Ω", real=False)
    detuning_symbol = smp.Symbol("δ", real=True)

    symbolic_matrices: dict[str, smp.Matrix] = {}
    for field in coupling_matrices.values():
        pol_name = field.fields[0].polarization.name  # type: ignore[union-attr]
        polarization_symbol = smp.Symbol(pol_name, real=True)
        H_symbolic = lindblad.generate_rwa_symbolic_hamiltonian(
            ground_states + excited_states,
            H_diag,
            [field],
            [rabi_symbol],
            [detuning_symbol],
            pols=[[polarization_symbol]],
        )
        H_symbolic = H_symbolic.subs(polarization_symbol, 1.0)

        # Apply state compaction
        H_compact, _ = _apply_state_compaction(
            H_symbolic, ground_states + excited_states, qn_compact
        )
        symbolic_matrices[pol_name] = H_compact

    # Get the final compacted state list
    QN_compact_final = _compact_state_list(ground_states + excited_states, qn_compact)

    C_array = couplings.collapse_matrices(
        ground_states + excited_states,
        ground_states,
        excited_states,
        gamma=constants.Γ,
        qn_compact=qn_compact,
    )
    return symbolic_matrices, C_array, coupling_matrices, QN_compact_final  # type: ignore[return-value]


def generate_system(
    symbolic_matrices: dict[str, SymbolicMatrix],
    C_array: CollapseOperatorArray,
    polarization: str,
) -> tuple[Any, Any, list[Any], Any]:
    """Generate symbolic ODE system for a specific polarization.

    Creates the symbolic Hamiltonian and dissipation matrices with Gaussian
    time-dependence for the Rabi frequency. These can be lambdified later
    for numerical integration.

    Args:
        symbolic_matrices: Dict mapping polarization name to symbolic Hamiltonian.
        C_array: Array of collapse operators for spontaneous decay.
        polarization: Laser polarization ("σm", "σp", "Z", "X", or "Y").

    Returns:
        A tuple containing:
            - ham: Symbolic Hamiltonian contribution to dρ/dt (smp.Matrix)
            - dis: Symbolic dissipation contribution to dρ/dt (smp.Matrix)
            - parameters: List of symbols [t, Ω, δ, μ, σ, ρ] for lambdification
            - gaussian_expr: Symbolic Gaussian beam profile expression (smp.Expr)
    """
    # Define time symbol and Gaussian beam profile
    t = smp.Symbol("t", real=True)
    mu = smp.Symbol("μ", real=True)
    sigma = smp.Symbol("σ", real=True)
    gaussian_expr = smp.exp(-((t - mu) ** 2) / (2 * sigma**2))  # type: ignore[operator]

    # Substitute Gaussian time-dependence into Rabi frequency
    rabi_sym = smp.Symbol("Ω", real=False)
    H_with_gaussian = symbolic_matrices[polarization].subs(
        rabi_sym,
        rabi_sym * gaussian_expr,  # type: ignore[operator]
    )

    ham, dis = generate_system_of_equations_symbolic(
        H_with_gaussian,
        C_array=C_array,
        split_output=True,
    )

    # Get matrix dimension
    n_states: int = ham.shape[0]  # type: ignore[union-attr]

    # Create lambdified functions for numerical integration
    parameters = [
        t,
        smp.Symbol("Ω", real=False),
        smp.Symbol("δ", real=True),
        mu,
        sigma,
        smp.MatrixSymbol("ρ", n_states, n_states),
    ]
    return ham, dis, parameters, gaussian_expr


# =============================================================================
# OBE Solver
# =============================================================================


def solve_obe(
    transition: Transition,
    reduced_ham: ReducedHamiltonian,
    polarization: str,
    power: float,
    detuning: float,
    beamsize: float,
    velocity: float,
) -> OBESolveResult:
    """Solve the optical Bloch equations for a molecular beam traversing a laser.

    Simulates the density matrix evolution as molecules pass through a Gaussian
    laser beam. The molecules start with population distributed across ground
    states that couple to excited states, and evolve according to the Lindblad
    master equation.

    Args:
        transition: The optical transition being driven.
        reduced_ham: The reduced Hamiltonian containing state energies.
        polarization: Laser polarization ("σm", "σp", "Z", "X", or "Y").
        power: Laser power in milliwatts (mW).
        detuning: Laser detuning from resonance in MHz.
        beamsize: Laser beam diameter (1/e² width) in mm.
        velocity: Molecular beam velocity in m/s.

    Returns:
        OBESolveResult containing time evolution, populations, photon count,
        Hamiltonian, Gaussian profile, and quantum states.

    Example:
        >>> result = solve_obe(
        ...     transition=my_transition,
        ...     reduced_ham=H_reduced,
        ...     polarization="Z",
        ...     power=100.0,  # 100 mW
        ...     detuning=0.0,  # On resonance
        ...     beamsize=2.0,  # 2 mm diameter
        ...     velocity=200.0,  # 200 m/s
        ... )
        >>> print(f"Scattered {result.nphotons:.1f} photons")
    """
    polarization = polarization.replace("+", "p").replace("-", "m")

    symbolic_matrices, C_array, coupling_matrices, QN_compact = (
        generate_hamiltonian_collapse(transition, reduced_ham)
    )

    ham, dis, parameters, gaussian_expr = generate_system(
        symbolic_matrices,
        C_array,
        polarization,
    )

    ham_func = smp.lambdify(parameters, ham, modules=["numpy"])
    dis_func = smp.lambdify(parameters[-1], dis, modules=["numpy"])

    # Compute beam and timing parameters
    beam_1sigma, t_center, sigma_t, tspan = _compute_beam_parameters(beamsize, velocity)

    main_coupling = float(np.abs(coupling_matrices[polarization].main_coupling))
    rabi_rate = utils.rabi.power_to_rabi_gaussian_beam(
        power / 1e3,  # mW to W
        main_coupling,
        beam_1sigma,
        beam_1sigma,
    )

    n_states: int = symbolic_matrices[polarization].shape[0]

    def lindblad_ode(
        t_val: float,
        u: npt.NDArray[np.complex128],
        omega: complex,
        delta: float,
        mu: float,
        sigma: float,
    ) -> npt.NDArray[np.complex128]:
        """Right-hand side of Lindblad master equation."""
        rho = u.reshape((n_states, n_states))
        drho = ham_func(t_val, omega, delta, mu, sigma, rho) + dis_func(rho)  # type: ignore[operator]
        return drho.flatten()  # type: ignore[return-value]

    # Initialize density matrix with population distributed over coupled ground states
    u = np.zeros((n_states, n_states), dtype=np.complex128)

    rows, cols = np.nonzero(np.triu(symbolic_matrices[polarization]))
    nz_pairs_upper = list(zip(rows, cols))
    nz_pairs_upper = [(r, c) for r, c in nz_pairs_upper if r != c]
    total_nonzero = len(nz_pairs_upper)
    for r, c in nz_pairs_upper:
        u[r, r] = 1.0 / total_nonzero

    # Indices for extracting diagonal elements (populations) from flattened array
    diag_flat_idx = np.arange(n_states**2).reshape(n_states, n_states).diagonal()

    # Solve the ODE
    sol = solve_ivp(
        lindblad_ode,
        t_span=tspan,
        y0=u.flatten(),
        args=(
            rabi_rate,
            detuning * 2 * np.pi * 1e6,
            t_center,
            sigma_t,
        ),  # Convert MHz to rad/s
    )

    # Extract populations
    populations = sol.y[diag_flat_idx, :].real.T

    # Calculate number of scattered photons
    qn_select_excited = states.QuantumSelector(electronic=states.ElectronicState.B)
    indices_excited_compact = qn_select_excited.get_indices(QN_compact)
    excited_pop = sol.y[diag_flat_idx, :][indices_excited_compact, :].sum(axis=0).real
    nphotons = float(np.trapezoid(excited_pop, sol.t) * constants.Γ)

    # Evaluate Gaussian profile at solution time points
    gaussian_profile = np.array(
        [
            float(
                gaussian_expr.subs(parameters[-3], t_center)  # type: ignore[union-attr]
                .subs(parameters[-2], sigma_t)
                .subs(parameters[0], ti)
            )
            for ti in np.linspace(*tspan, num=101)
        ],
        dtype=np.float64,
    )

    return OBESolveResult(
        time=sol.t,
        populations=populations,
        nphotons=nphotons,
        hamiltonian=symbolic_matrices[polarization],
        gaussian_profile=(np.linspace(*tspan, num=101), gaussian_profile),
        states=QN_compact,
        rabi_rate=rabi_rate,
    )


# Type alias for precomputed system dictionary
HamiltonianCollapseResult = tuple[
    dict[str, SymbolicMatrix],
    CollapseOperatorArray,
    dict[str, couplings.CouplingFields],
    StateList,
]
ODESystemResult = tuple[
    Any, Any, list[Any], Any
]  # (ham, dis, parameters, gaussian_expr)


def solve_obe_precompute(
    transition: Transition,
    polarization: str,
    power: float,
    detuning: float,
    beamsize: float,
    velocity: float,
    precomputed_transitions: dict,
) -> OBESolveResult:
    """Solve OBE using precomputed symbolic systems.

    Uses precomputed Hamiltonians and collapse operators to solve the optical
    Bloch equations, avoiding repeated symbolic computation.

    Args:
        transition: The optical transition being driven.
        polarization: Laser polarization ("σm", "σp", "Z", "X", or "Y").
        power: Laser power in milliwatts (mW).
        detuning: Laser detuning from resonance in MHz.
        beamsize: Laser beam diameter (1/e² width) in mm.
        velocity: Molecular beam velocity in m/s.
        system_dict: Precomputed dict mapping transition to
            (symbolic_matrices, C_array, coupling_matrices, QN_compact).
        ode_dict: Precomputed dict mapping transition to dict of polarization
            to (ham, dis, parameters, gaussian_expr).

    Returns:
        OBESolveResult containing time evolution, populations, photon count,
        Hamiltonian, Gaussian profile, and quantum states.
    """
    polarization = polarization.replace("+", "p").replace("-", "m")

    (
        (symbolic_matrices, C_array, coupling_matrices, QN_compact),
        trans,
    ) = precomputed_transitions[transition.transition]

    ham, dis, parameters, gaussian_expr = trans[polarization]

    ham_func = smp.lambdify(parameters, ham, modules=["numpy"])
    dis_func = smp.lambdify(parameters[-1], dis, modules=["numpy"])

    # Compute beam and timing parameters
    beam_1sigma, t_center, sigma_t, tspan = _compute_beam_parameters(beamsize, velocity)

    main_coupling = float(np.abs(coupling_matrices[polarization].main_coupling))
    rabi_rate = utils.rabi.power_to_rabi_gaussian_beam(
        power / 1e3,  # mW to W
        main_coupling,
        beam_1sigma,
        beam_1sigma,
    )

    n_states: int = symbolic_matrices[polarization].shape[0]

    def lindblad_ode(
        t_val: float,
        u: npt.NDArray[np.complex128],
        omega: complex,
        delta: float,
        mu: float,
        sigma: float,
    ) -> npt.NDArray[np.complex128]:
        """Right-hand side of Lindblad master equation."""
        rho = u.reshape((n_states, n_states))
        drho = ham_func(t_val, omega, delta, mu, sigma, rho) + dis_func(rho)  # type: ignore[operator]
        return drho.flatten()  # type: ignore[return-value]

    # Initialize density matrix with population distributed over coupled ground states
    u = np.zeros((n_states, n_states), dtype=np.complex128)

    rows, cols = np.nonzero(np.triu(symbolic_matrices[polarization]))
    nz_pairs_upper = list(zip(rows, cols))
    nz_pairs_upper = [(r, c) for r, c in nz_pairs_upper if r != c]
    total_nonzero = len(nz_pairs_upper)
    for r, c in nz_pairs_upper:
        u[r, r] = 1.0 / total_nonzero

    # Indices for extracting diagonal elements (populations) from flattened array
    diag_flat_idx = np.arange(n_states**2).reshape(n_states, n_states).diagonal()

    # Solve the ODE
    sol = solve_ivp(
        lindblad_ode,
        t_span=tspan,
        y0=u.flatten(),
        args=(
            rabi_rate,
            detuning * 2 * np.pi * 1e6,
            t_center,
            sigma_t,
        ),  # Convert MHz to rad/s
    )

    # Extract populations
    populations = sol.y[diag_flat_idx, :].real.T

    # Calculate number of scattered photons
    qn_select_excited = states.QuantumSelector(electronic=states.ElectronicState.B)
    indices_excited_compact = qn_select_excited.get_indices(QN_compact)
    excited_pop = sol.y[diag_flat_idx, :][indices_excited_compact, :].sum(axis=0).real
    nphotons = float(np.trapezoid(excited_pop, sol.t) * constants.Γ)

    print(sol.y.shape)
    print(sol.y[diag_flat_idx, :].shape)
    print(indices_excited_compact)

    # Evaluate Gaussian profile at solution time points
    expr = gaussian_expr.subs(parameters[-3], t_center).subs(parameters[-2], sigma_t)
    gaussian_profile = np.array(
        [float(expr.subs(parameters[0], ti)) for ti in np.linspace(*tspan, num=101)],
        dtype=np.float64,
    )

    return OBESolveResult(
        time=sol.t,
        populations=populations,
        nphotons=nphotons,
        hamiltonian=symbolic_matrices[polarization],
        gaussian_profile=(np.linspace(*tspan, num=101), gaussian_profile),
        states=QN_compact,
        rabi_rate=rabi_rate,
    )
