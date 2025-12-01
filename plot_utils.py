import numpy as np
import plotly.graph_objects as go


def generate_plot(t, y, beam, labels) -> go.Figure:
    tbeam, beam = beam
    fig = go.Figure()
    for i, label in enumerate(labels):
        fig.add_trace(
            go.Scatter(
                x=t * 1e6,
                y=y[:, i],
                name=label,
                meta=[label],
                hovertemplate=(
                    "%{meta[0]}<br>time = %{x:.2f}<br>ρ = %{y:.2f}<extra></extra>"
                ),
                mode="lines",
                showlegend=True,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=tbeam * 1e6,
            y=beam * y.max(),
            name="beam profile rabi",
            meta=["beam profile rabi"],
            hovertemplate="%{meta[0]}",
            mode="lines",
            showlegend=False,
        )
    )
    fig.update_layout(
        title="",
        xaxis_title="time [μs]",
        yaxis_title="population",
        legend_title="states",
        font=dict(size=14),
    )
    return fig
