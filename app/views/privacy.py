"""Privacy: how noise, rounds and number of banks translate into epsilon."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from src.accountant import compute_epsilon

t = ui.tokens()

st.title("How much privacy does the noise buy?")
ui.lede(
    "Differential privacy adds random noise to the shared model so it can't reveal whether "
    "any one bank took part. The guarantee is measured by ε: smaller is safer, and values "
    "up to about 10 are commonly treated as meaningful. More banks means each one's update "
    "is a smaller part of the average, so the same noise hides it better."
)

BANK_OPTIONS = [4, 8, 16, 32, 64, 128, 256, 1024]
NOISE_OPTIONS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]

c = st.columns(4, gap="medium")
banks = c[0].select_slider("Banks taking part", options=BANK_OPTIONS, value=4)
noise = c[1].select_slider("Noise level", options=NOISE_OPTIONS, value=0.25,
                           help="Standard deviation of the noise added to the averaged update, "
                                "relative to the cap on each bank's update.")
rounds = c[2].slider("Training rounds", 1, 100, 15)
delta = c[3].select_slider("δ (chance the guarantee fails)",
                           options=[1e-3, 1e-4, 1e-5, 1e-6, 1e-7], value=1e-5,
                           format_func=lambda d: f"{d:.0e}")

eps = compute_epsilon(noise, rounds, [1] * banks, delta)
if eps <= 1:
    verdict = "Strong protection: very little can be learned about any single bank."
elif eps <= 10:
    verdict = "Meaningful protection, within the range most deployments aim for."
elif eps <= 100:
    verdict = "Weak protection: an observer could tell with some confidence whether a bank took part."
else:
    verdict = "Little practical protection. The noise is too small relative to one bank's influence."

readout, chart = st.columns([1, 2.3], gap="large")
with readout:
    st.markdown(f'<div class="eps num">ε = {ui.fmt_eps(eps)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="verdict{" flagged" if eps > 10 else ""}">{verdict}</div>',
                unsafe_allow_html=True)
    ui.note(f"With {banks} equal banks, one bank moves the average by at most 1/{banks} of the "
            f"update cap, while the noise added is {noise:g} times that cap, every round for "
            f"{rounds} rounds.")

    bench = ui.load_benchmarks()
    if bench is not None and banks == 4:
        priv = bench[(bench.experiment == "privacy")]
        nearest = priv[priv.epsilon.notna()].assign(gap=lambda d: (np.log(d.epsilon) - np.log(eps)).abs())
        row = nearest.nsmallest(1, "gap").iloc[0]
        base = priv[priv.setting == "no DP"].pr_auc.mean()
        score = priv[priv.setting == row.setting].pr_auc.mean()
        ui.note(f"In the benchmark with 4 banks, the closest setting ({row.setting.replace('z=', 'noise ')}, "
                f"ε ≈ {ui.fmt_eps(row.epsilon)}) scored a PR-AUC of {score:.2f}, against "
                f"{base:.2f} with no noise.")

with chart:
    noise_grid = np.logspace(np.log10(0.003), np.log10(3), 60)
    fig = go.Figure()
    fig.add_hrect(y0=1e-2, y1=10, fillcolor=t["band"], line_width=0, layer="below",
                  annotation_text="meaningful privacy", annotation_position="bottom right",
                  annotation_font=dict(color=t["muted"], size=11))
    for color, b in zip(t["ramp"], [4, 16, 64, 256]):
        eps_line = [compute_epsilon(z, rounds, [1] * b, delta) for z in noise_grid]
        fig.add_trace(go.Scatter(
            x=noise_grid, y=eps_line, mode="lines", name=f"{b} banks",
            line=dict(color=color, width=2),
            hovertemplate=f"{b} banks<br>noise %{{x:.3f}}<br>ε = %{{y:,.2f}}<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=[noise], y=[eps], mode="markers", name="Your setting",
        marker=dict(color=t["paper"], size=14, line=dict(color=t["ink"], width=3)),
        hovertemplate=f"{banks} banks<br>noise {noise:g}<br>ε = {ui.fmt_eps(eps)}<extra></extra>",
    ))
    ui.style(fig, height=400)
    fig.update_xaxes(type="log", title_text="Noise level (log scale)",
                     tickvals=[0.003, 0.01, 0.03, 0.1, 0.3, 1, 3],
                     ticktext=["0.003", "0.01", "0.03", "0.1", "0.3", "1", "3"])
    fig.update_yaxes(type="log", title_text="ε after training (log scale)", dtick=1,
                     range=[np.log10(0.05), np.log10(1e6)])
    ui.show(fig, key="eps-curves")


def noise_for(target: float, b: int) -> float:
    lo, hi = 1e-6, 100.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if compute_epsilon(mid, rounds, [1] * b, delta) > target else (lo, mid)
    return hi


st.markdown("#### Noise needed for ε = 8")
needed = pd.DataFrame({"Banks": BANK_OPTIONS,
                       "Noise level": [round(noise_for(8.0, b), 4) for b in BANK_OPTIONS]})
needed["Noise relative to one bank's influence"] = (needed["Noise level"] * needed["Banks"]).round(2)
st.dataframe(needed, hide_index=True, use_container_width=False)
ui.note("The noise relative to one bank's influence stays the same, so the absolute noise "
        "shrinks as banks join. With 4 banks the required noise swamps the signal; with "
        "hundreds it becomes small enough for the model to keep learning.")
