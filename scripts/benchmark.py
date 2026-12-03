"""Reproduce the accuracy table in the README.

Runs each scenario for several seeds (headless, still strictly online) and
compares the classifier with an *oracle* that is handed the true sign of the
measured distance. The oracle is the ceiling set by GPS noise alone.

    python scripts/benchmark.py [--minutes 20] [--seeds 5]
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from region_classifier.classifier import OUTSIDE
from region_classifier.config import AppConfig, load_config
from region_classifier.simulation import Simulation

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS: dict[str, Path | None] = {
    "default (circle + L-shape)": None,
    "warehouse_yard (robot)": ROOT / "examples" / "warehouse_yard.toml",
    "city_drive (car)": ROOT / "examples" / "city_drive.toml",
}


def evaluate(cfg: AppConfig, seconds: float) -> tuple[int, int, int, int, int, int, int, int]:
    sim = Simulation(cfg)
    oracle_ok = oracle_clear_ok = 0
    last = cfg.simulation.initial_region
    for tick in sim.ticks_until(seconds):
        fix = tick.measured_position
        if fix is not None:
            last = next((n for n, s in cfg.regions.items() if s.contains(fix)), OUTSIDE)
        oracle_ok += last == tick.truth
        if tick.truth_boundary_distance > cfg.simulation.score_margin:
            oracle_clear_ok += last == tick.truth
    s = sim.score
    return (
        s.samples,
        s.correct,
        s.clear_samples,
        s.clear_correct,
        oracle_ok,
        oracle_clear_ok,
        s.reported_transitions,
        s.true_transitions,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    print(
        "| Scenario | Accuracy (all) | Accuracy (>2 m from boundary) "
        "| Oracle (all / >2 m) | Transitions reported / true |"
    )
    print("|---|---|---|---|---|")
    for name, path in SCENARIOS.items():
        base = load_config(path)
        tot = [0] * 8
        for seed in range(1, args.seeds + 1):
            cfg = dataclasses.replace(
                base, simulation=dataclasses.replace(base.simulation, seed=seed)
            )
            tot = [a + b for a, b in zip(tot, evaluate(cfg, args.minutes * 60), strict=True)]
        n, ok, nc, okc, o_ok, o_okc, rep, true = tot
        print(
            f"| {name} | {ok / n:.2%} | {okc / nc:.2%} | {o_ok / n:.2%} / {o_okc / nc:.2%} "
            f"| {rep} / {true} |"
        )


if __name__ == "__main__":
    main()
