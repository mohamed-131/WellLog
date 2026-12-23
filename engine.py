"""Execution adapter for the protected, script-style data.py algorithm."""
from __future__ import annotations

import contextlib
import io
import os
import runpy
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class AnalysisError(RuntimeError):
    """A user-facing error raised when the input cannot be analysed."""


@dataclass
class AnalysisResult:
    reference: pd.DataFrame
    repeat: pd.DataFrame
    ref_peaks: pd.DataFrame
    rep_peaks: pd.DataFrame
    corrections: pd.DataFrame
    validation: pd.DataFrame
    gamma_correlation: pd.DataFrame
    qc: pd.DataFrame
    metadata: dict[str, Any]
    console: str = ""


def _frame_from_globals(namespace: dict[str, Any], name: str) -> pd.DataFrame:
    frame = namespace.get(name)
    if not isinstance(frame, pd.DataFrame):
        raise AnalysisError(f"The algorithm did not produce its {name} logging pass.")
    missing = {"DEPTH", "GR", "CCL"}.difference(frame.columns)
    if missing:
        raise AnalysisError(f"{name.title()} is missing required channel(s): {', '.join(sorted(missing))}.")
    return frame.copy()


def _pairs(values: Any, label: str) -> pd.DataFrame:
    values = list(values or [])
    if not values:
        raise AnalysisError(f"No casing collars were detected in the {label} pass.")
    return pd.DataFrame(values, columns=[f"{label}_depth", f"{label}_ccl"])


def _finite(value: Any) -> float:
    return float(value) if value is not None and np.isfinite(value) else float("nan")


def run_analysis(uploaded_path: str | os.PathLike[str], algorithm_path: str | os.PathLike[str] | None = None) -> AnalysisResult:
    """Run data.py in isolation and return only data produced by that script."""
    source = Path(uploaded_path)
    if not source.is_file():
        raise AnalysisError("The uploaded file could not be found.")
    if source.suffix.upper() not in {".DLS", ".DLIS"}:
        raise AnalysisError("Unsupported file type. Upload a .DLS or .DLIS file.")
    algorithm = Path(algorithm_path) if algorithm_path else Path(__file__).with_name("data.py")
    if not algorithm.is_file():
        raise AnalysisError("The protected algorithm file data.py is unavailable.")
    with tempfile.TemporaryDirectory(prefix="welllog-") as work:
        shutil.copy2(source, Path(work) / "WESTMEREENIE18SBT.DLS")
        copied_algorithm = Path(work) / "data.py"
        shutil.copy2(algorithm, copied_algorithm)
        stdout = io.StringIO()
        try:
            previous_directory = os.getcwd()
            os.chdir(work)
            os.environ.setdefault("MPLBACKEND", "Agg")
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
                namespace = runpy.run_path(str(copied_algorithm), run_name="__main__")
            os.chdir(previous_directory)
        except Exception as exc:
            try:
                os.chdir(previous_directory)
            except UnboundLocalError:
                pass
            detail = str(exc).strip() or exc.__class__.__name__
            raise AnalysisError(f"Analysis could not be completed: {detail}") from exc

    reference = _frame_from_globals(namespace, "ref")
    repeat = _frame_from_globals(namespace, "rep")
    ref_peaks = _pairs(namespace.get("ref_peaks"), "reference")
    rep_peaks = _pairs(namespace.get("rep_peaks"), "repeat")
    corrections_raw = np.asarray(namespace.get("corrections", []), dtype=float)
    if not len(corrections_raw):
        raise AnalysisError("No matched casing collars were available for correction.")
    corrections = pd.DataFrame({
        "collar_number": np.arange(1, len(corrections_raw) + 1),
        "reference_depth_m": ref_peaks["reference_depth"].to_numpy()[:len(corrections_raw)],
        "repeat_depth_m": rep_peaks["repeat_depth"].to_numpy()[:len(corrections_raw)],
        "correction_m": corrections_raw,
    })
    validation = pd.DataFrame({
        "model": ["Baseline", "Global", "Linear", "Local"],
        "rmse_m": [_finite(namespace.get("rmse3")), _finite(namespace.get("rmse")), _finite(namespace.get("rmse1")), _finite(namespace.get("rmse2"))],
    })
    gamma = pd.DataFrame({
        "model": ["Baseline", "Global", "Linear", "Local"],
        "correlation": [_finite(namespace.get("corr_baseline")), _finite(namespace.get("corr_global")), _finite(namespace.get("corr_linear")), _finite(namespace.get("corr_local"))],
    })
    local_errors = np.asarray(namespace.get("local_errors", []), dtype=float)
    qc_threshold = float(namespace.get("qc_threshold", 0.1524))
    qc = corrections.copy()
    qc["validation_error_m"] = local_errors[:len(qc)]
    qc["flagged"] = qc["validation_error_m"].abs() > qc_threshold
    algorithm_ref = namespace.get("ref")
    algorithm_rep = namespace.get("rep")
    metadata = {
        "reference_range_m": (float(reference.DEPTH.min()), float(reference.DEPTH.max())),
        "repeat_range_m": (float(repeat.DEPTH.min()), float(repeat.DEPTH.max())),
        "overlap_range_m": (float(namespace.get("start_depth")), float(namespace.get("finish_depth"))),
        "reference_sampling_m": float(algorithm_ref.DEPTH.diff().mean()),
        "repeat_sampling_m": float(algorithm_rep.DEPTH.diff().mean()),
        "qc_threshold_m": qc_threshold,
        "flagged_count": int(qc["flagged"].sum()),
        "collar_count": int(len(corrections)),
        "valid_gr_measurements": int(namespace.get("valid", np.array([])).sum()),
    }
    return AnalysisResult(reference, repeat, ref_peaks, rep_peaks, corrections, validation, gamma, qc, metadata, stdout.getvalue())


def corrected_export(result: AnalysisResult) -> pd.DataFrame:
    columns = [c for c in ["DEPTH", "DEPTH_GLOBAL", "DEPTH_LINEAR", "DEPTH_LOCAL", "GR", "CCL"] if c in result.repeat]
    return result.repeat[columns].copy()
