import csv
import io
from pathlib import Path

import pytest

from region_classifier.cli import main
from region_classifier.config import load_config
from region_classifier.simulation import Simulation
from region_classifier.views.terminal import TerminalView


def test_print_default_config(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--print-default-config"]) == 0
    assert "[regions.A]" in capsys.readouterr().out


def test_fast_mode_prints_transitions_and_summary(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    log = tmp_path / "ticks.csv"
    assert main(["-m", "fast", "-d", "60", "--log-csv", str(log)]) == 0
    out = capsys.readouterr().out
    assert "Outside -> A" in out
    assert "Summary: samples=" in out
    with log.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 500
    assert {"t", "classified", "truth", "dist_A", "dist_B"} <= set(rows[0])


def test_fast_mode_requires_duration(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["-m", "fast", "-d", "0"]) == 2
    assert "finite" in capsys.readouterr().err


def test_bad_config_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "bad.toml"
    cfg.write_text('[regions.A]\nshape = "blob"\n', encoding="utf-8")
    assert main(["-c", str(cfg), "-m", "fast", "-d", "1"]) == 2
    assert "configuration error" in capsys.readouterr().err
    assert main(["-m", "fast", "-d", "1", "-t", "-1"]) == 2


def test_record_gif(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    out = tmp_path / "demo.gif"
    assert main(["--record", str(out), "-d", "2"]) == 0
    assert out.stat().st_size > 0


def test_terminal_view_status_line() -> None:
    sim = Simulation(load_config())
    buf = io.StringIO()
    view = TerminalView(sim, stream=buf, color=True, status_line=False)
    for tick in sim.ticks_until(30):
        view.render(tick)
    view.close()
    text = buf.getvalue()
    assert "\033[" in text  # coloured transition labels
    assert "Summary:" in text
