import pickle
from pathlib import Path

import numpy as np
import numpy.typing as npt
import streamlit as st
import sympy as smp
from centrex_tlf import hamiltonian

from generate_obe_system import OBESolveResult, solve_obe, solve_obe_precompute
from generate_transitions import Transition
from plot_utils import generate_plot
from utils import parse_transition

st.set_page_config(page_title="CeNTREX Transition Simulator")

file_path = Path(__file__).parent.absolute()

pickled_files = [file.stem for file in file_path.glob("*.pkl")]

if "sorted_transitions" not in st.session_state:
    if "sorted_transitions" in pickled_files:
        with open(file_path / "sorted_transitions.pkl", "rb") as f:
            sorted_transitions: list[Transition] = pickle.load(f)
        print("opened file")
    else:
        raise RuntimeError(
            "No precomputed transitions found. Please run 'compute_transitions.py' to generate the required data."
        )
    st.session_state["sorted_transitions"] = sorted_transitions
else:
    sorted_transitions = st.session_state["sorted_transitions"]


# if "reduced_hamiltonian" not in st.session_state:
#     if "hamiltonian" in pickled_files:
#         with open(file_path / "hamiltonian.pkl", "rb") as f:
#             reduced_hamiltonian: hamiltonian.reduced_hamiltonian.ReducedHamiltonianTotal = pickle.load(
#                 f
#             )
#         print("opened file")
#     else:
#         raise RuntimeError(
#             "No precomputed hamiltonian found. Please run 'compute_transitions.py' to generate the required data."
#         )
#     st.session_state["reduced_hamiltonian"] = reduced_hamiltonian
# else:
#     reduced_hamiltonian = st.session_state["reduced_hamiltonian"]

if "precomputed_transitions" not in st.session_state:
    if "precomputed_transitions" in pickled_files:
        with open(file_path / "precomputed_transitions.pkl", "rb") as f:
            precomputed_transitions = pickle.load(f)
        print("opened file")
    else:
        raise RuntimeError(
            "No precomputed_transitions found. Please run 'compute_transitions.py' to generate the required data."
        )
    st.session_state["precomputed_transitions"] = precomputed_transitions
else:
    precomputed_transitions = st.session_state["precomputed_transitions"]

transition_names = np.unique([trans.transition.name for trans in sorted_transitions])
transition_names.sort()


with st.sidebar:
    st.title("Transition simulator")
    transition_selector = st.selectbox(label="Transition", options=transition_names)
    transition_types = st.multiselect(
        label="Transition Types",
        options=["R", "P", "Q"],
        default=["R", "P", "Q"],
    )

    polarization_selector = st.selectbox(
        label="Polarization", options=["σ+", "σ-", "Z", "X", "Y"]
    )

    power_selector = st.number_input(label="Power [mW]", value=30, step=1)

    detuning_selector = st.number_input(label="Detuning [MHz]", value=0.0, step=0.25)

    beamsize_selector = st.number_input(label="Beam Size 4σ [mm]", value=2.0, step=0.1)

    velocity_selector = st.number_input(label="Velocity [m/s]", value=184, step=2)

    run = st.button("Run")


def solve_system():
    error = False
    if len(transition_selector) == 0:
        st.error("No transitions selected")
        error = True
    if transition_types and transition_selector[0] not in transition_types:
        st.error(
            f"Selected transition type '{transition_selector[0]}' is not in the filter. Please select '{transition_selector[0]}' in Transition Types."
        )
        error = True
    if error:
        return

    transition_parsed = parse_transition(transition_selector)

    idx_select = next(
        (
            idx
            for idx, obj in enumerate(sorted_transitions)
            if obj.transition == transition_parsed
        ),
        None,  # default if not found
    )
    if idx_select is None:
        raise ValueError("Transition of interest not found in transitions list.")

    # result = solve_obe(
    #     sorted_transitions[idx_select],
    #     reduced_hamiltonian,
    #     polarization_selector,
    #     power_selector,
    #     detuning_selector,
    #     beamsize_selector,
    #     velocity_selector,
    # )
    result = solve_obe_precompute(
        sorted_transitions[idx_select],
        polarization_selector,
        power_selector,
        detuning_selector,
        beamsize_selector,
        velocity_selector,
        precomputed_transitions,
    )
    labels = [
        qn.largest.state_string_custom(["electronic", "J", "F", "mF"]).replace(" ", "")
        for qn in result.states
    ]
    fig = generate_plot(
        result.time,
        result.populations,
        result.gaussian_profile,
        labels,
    )

    st.title(f"{transition_parsed.name}", width="stretch")
    st.plotly_chart(fig, width="stretch")
    st.divider(width="stretch")
    st.subheader(f"{result.nphotons:.2f} scattered photons per molecule")
    st.subheader(f"full Ω = {result.rabi_rate / (2 * np.pi * 1e6):.2f} MHz")

    # st.latex(smp.latex(result.hamiltonian))


if run:
    with st.spinner("Running solver..."):
        solve_system()
