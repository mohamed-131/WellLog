from __future__ import annotations
from pathlib import Path
import tempfile
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from engine import AnalysisError, AnalysisResult, corrected_export, run_analysis

st.set_page_config(page_title="WellLog | Wireline Alignment QC", layout="wide", initial_sidebar_state="expanded")

def line_chart(result: AnalysisResult, channel: str, corrected: str, title: str, unit: str) -> None:
    ref, rep = result.reference, result.repeat
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ref.DEPTH, y=ref[channel], name="Reference", mode="lines"))
    fig.add_trace(go.Scatter(x=rep.DEPTH, y=rep[channel], name="Repeat — original", mode="lines", opacity=.55))
    fig.add_trace(go.Scatter(x=rep[corrected], y=rep[channel], name=f"Repeat — {corrected.removeprefix('DEPTH_').title()}", mode="lines"))
    for depth in result.ref_peaks.reference_depth: fig.add_vline(x=depth, line_width=1, line_dash="dot", line_color="#8da9c4", opacity=.45)
    fig.update_layout(title=title, height=470, hovermode="x unified", legend=dict(orientation="h", y=1.08), margin=dict(l=10, r=10, t=60, b=10))
    fig.update_xaxes(title="Depth (m)", autorange="reversed"); fig.update_yaxes(title=f"{channel} ({unit})")
    st.plotly_chart(fig, use_container_width=True, key=f"chart-{channel}")

def download(label: str, frame, filename: str) -> None:
    st.download_button(label, frame.to_csv(index=False).encode(), filename, "text/csv", use_container_width=True)

def render(result: AnalysisResult, filename: str) -> None:
    st.subheader("Analysis overview")
    meta = result.metadata
    best = result.validation.loc[result.validation.rmse_m.idxmin(), "model"]
    baseline = float(result.validation.loc[result.validation.model == "Baseline", "rmse_m"].iloc[0]); local = float(result.validation.loc[result.validation.model == "Local", "rmse_m"].iloc[0])
    reduction = (1 - local / baseline) * 100 if baseline else float("nan")
    cols = st.columns(6)
    values = [("Matched collars", str(meta["collar_count"])), ("Baseline RMSE", f"{baseline * 100:.2f} cm"), ("Local RMSE", f"{local * 100:.2f} cm"), ("Error reduction", f"{reduction:.1f}%"), ("Best validation model", best), ("QC flags", str(meta["flagged_count"]))]
    for col, (label, value) in zip(cols, values): col.metric(label, value)
    st.caption(f"Reference {meta['reference_range_m'][0]:.2f}–{meta['reference_range_m'][1]:.2f} m · Repeat {meta['repeat_range_m'][0]:.2f}–{meta['repeat_range_m'][1]:.2f} m · Overlap {meta['overlap_range_m'][0]:.2f}–{meta['overlap_range_m'][1]:.2f} m · Sampling {meta['repeat_sampling_m']:.4f} m")
    tabs = st.tabs(["Wireline comparison", "Depth correction", "Validation", "Quality control", "Exports"])
    with tabs[0]:
        model = st.selectbox("Corrected depth model", ["DEPTH_GLOBAL", "DEPTH_LINEAR", "DEPTH_LOCAL"], format_func=lambda x: x.removeprefix("DEPTH_").title())
        a, b = st.columns(2)
        with a: line_chart(result, "CCL", model, "Casing Collar Locator alignment", "mV")
        with b: line_chart(result, "GR", model, "Gamma Ray alignment", "gAPI")
    with tabs[1]:
        fig = go.Figure(go.Scatter(x=result.corrections.reference_depth_m, y=result.corrections.correction_m * 100, mode="markers+lines", name="Observed collar corrections"))
        x = np.linspace(result.corrections.reference_depth_m.min(), result.corrections.reference_depth_m.max(), 150)
        nearest = np.abs(result.repeat.DEPTH.to_numpy()[:, None] - x).argmin(axis=0)
        for label, column in [("Global", "DEPTH_GLOBAL"), ("Linear", "DEPTH_LINEAR"), ("Local", "DEPTH_LOCAL")]:
            fig.add_trace(go.Scatter(x=x, y=(result.repeat.iloc[nearest][column].to_numpy() - result.repeat.iloc[nearest].DEPTH.to_numpy()) * 100, mode="lines", name=label))
        fig.update_layout(title="Depth correction versus recorded depth", height=500, hovermode="x unified"); fig.update_xaxes(title="Reference collar depth (m)"); fig.update_yaxes(title="Correction (cm)")
        st.plotly_chart(fig, use_container_width=True); st.dataframe(result.corrections, use_container_width=True, hide_index=True)
    with tabs[2]:
        st.caption("Held-out leave-one-collar-out validation produced by the protected algorithm.")
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Bar(x=result.validation.model, y=result.validation.rmse_m * 100, marker_color="#5d88ad")); fig.update_layout(title="Validation RMSE", height=380); fig.update_yaxes(title="RMSE (cm)"); st.plotly_chart(fig, use_container_width=True)
        with b:
            fig = go.Figure(go.Bar(x=result.gamma_correlation.model, y=result.gamma_correlation.correlation, marker_color="#789d78")); fig.update_layout(title="Gamma Ray validation correlation", height=380); fig.update_yaxes(title="Pearson correlation", range=[-1, 1]); st.plotly_chart(fig, use_container_width=True)
        st.dataframe(result.validation.assign(rmse_cm=result.validation.rmse_m * 100), use_container_width=True, hide_index=True)
    with tabs[3]:
        st.dataframe(result.qc, use_container_width=True, hide_index=True)
        if meta["flagged_count"]: st.warning(f"{meta['flagged_count']} collar(s) exceed the algorithm QC threshold of {meta['qc_threshold_m']:.4f} m and require manual review.")
        else: st.success("No collars exceeded the algorithm QC threshold.")
    with tabs[4]:
        download("Download corrected wireline CSV", corrected_export(result), f"{Path(filename).stem}_corrected.csv")
        download("Download model performance CSV", result.validation.assign(rmse_cm=result.validation.rmse_m * 100).merge(result.gamma_correlation, on="model"), f"{Path(filename).stem}_model_performance.csv")
        download("Download collars and QC CSV", result.qc, f"{Path(filename).stem}_collars_qc.csv")

st.markdown("# WellLog\n### Automated Wireline Data Alignment & Quality Control")
st.markdown("Upload a two-pass wireline file to inspect collar matching, depth correction, validation performance and QC findings.")
with st.sidebar:
    st.header("Input data")
    uploaded = st.file_uploader("Wireline file", type=["DLS", "DLIS", "dls", "dlis"], accept_multiple_files=False)
    run = bool(uploaded and st.button("Run analysis", type="primary", use_container_width=True))
    if uploaded: st.caption(f"{uploaded.name} · {uploaded.size / 1024:.1f} KB")
    st.divider(); st.caption("Required channels: DEPTH, GR and CCL in two logging passes.")
if uploaded and run:
    st.session_state.pop("analysis", None)
    with st.spinner("Executing wireline alignment algorithm…"):
        with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as handle:
            handle.write(uploaded.getbuffer()); temp_name = handle.name
        try: st.session_state.analysis = (run_analysis(temp_name), uploaded.name)
        except AnalysisError as exc: st.error(str(exc))
        finally: Path(temp_name).unlink(missing_ok=True)
if "analysis" in st.session_state: render(*st.session_state.analysis)
else: st.info("Choose a .DLS or .DLIS file and select Run analysis to begin.")
