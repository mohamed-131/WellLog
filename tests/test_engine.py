from pathlib import Path
import pytest
from engine import AnalysisError, run_analysis

ROOT = Path(__file__).parents[1]

def test_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("not a wireline file")
    with pytest.raises(AnalysisError, match="Unsupported file type"):
        run_analysis(path)

@pytest.mark.skipif(not (ROOT / "WESTMEREENIE18SBT.DLS").exists(), reason="local benchmark dataset is not present")
def test_local_benchmark_executes():
    result = run_analysis(ROOT / "WESTMEREENIE18SBT.DLS")
    assert result.metadata["collar_count"] > 0
    assert {"DEPTH", "GR", "CCL"}.issubset(result.repeat.columns)
    assert len(result.validation) == 4
