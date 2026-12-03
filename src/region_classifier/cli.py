"""Command-line entry point: ``region-sim`` / ``python -m region_classifier``."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from typing import TextIO

from region_classifier import __version__
from region_classifier.config import AppConfig, ConfigError, default_config_text, load_config
from region_classifier.simulation import RealtimePacer, Simulation, Tick
from region_classifier.views.terminal import TerminalView

log = logging.getLogger("region_classifier")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="region-sim",
        description="Real-time 2D region classification from distance-to-boundary readings.",
        epilog="Scenario (regions, path, motion, sensor, tuning) lives in a TOML file; "
        "see --print-default-config.",
    )
    p.add_argument("-c", "--config", metavar="FILE", help="scenario TOML (default: built-in)")
    p.add_argument(
        "-m",
        "--mode",
        choices=("gui", "terminal", "fast"),
        default="gui",
        help="gui: live plot window (default); terminal: live text; "
        "fast: no pacing, print transitions + summary",
    )
    p.add_argument(
        "-d",
        "--duration",
        type=float,
        metavar="SEC",
        help="simulated seconds to run (overrides config; 0 = forever)",
    )
    p.add_argument("-s", "--seed", type=int, help="random seed (overrides config)")
    p.add_argument(
        "-t",
        "--time-scale",
        type=float,
        metavar="X",
        help="speed-up factor vs. real time (overrides config)",
    )
    p.add_argument(
        "--record",
        metavar="FILE.gif",
        help="render the GUI to a GIF/MP4 instead of opening a window",
    )
    p.add_argument("--log-csv", metavar="FILE", help="write every tick to a CSV file")
    p.add_argument(
        "--print-default-config",
        action="store_true",
        help="print the built-in scenario TOML and exit",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _apply_overrides(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
    changes = {
        k: v
        for k, v in (
            ("duration", args.duration),
            ("seed", args.seed),
            ("time_scale", args.time_scale),
        )
        if v is not None
    }
    if not changes:
        return cfg
    try:
        sim_cfg = dataclasses.replace(cfg.simulation, **changes)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return dataclasses.replace(cfg, simulation=sim_cfg)


class CsvLogger:
    def __init__(self, stream: TextIO, regions: Sequence[str]) -> None:
        self._regions = list(regions)
        self._w = csv.writer(stream)
        self._w.writerow(
            [
                "t",
                "classified",
                "confidence",
                "truth",
                "true_x",
                "true_y",
                "fix_x",
                "fix_y",
                "speed",
            ]
            + [f"dist_{r}" for r in regions]
            + [f"signed_est_{r}" for r in regions]
        )

    def write(self, tick: Tick) -> None:
        fix = tick.measured_position
        c = tick.classification
        self._w.writerow(
            [
                f"{tick.t:.3f}",
                c.region,
                f"{c.confidence:.4f}",
                tick.truth,
                f"{tick.true_position[0]:.3f}",
                f"{tick.true_position[1]:.3f}",
                "" if fix is None else f"{fix[0]:.3f}",
                "" if fix is None else f"{fix[1]:.3f}",
                f"{tick.speed:.3f}",
            ]
            + [
                "" if tick.distances[r] is None else f"{tick.distances[r]:.3f}"
                for r in self._regions
            ]
            + [f"{c.signed_distance[r]:.3f}" for r in self._regions]
        )


def run_text(sim: Simulation, realtime: bool) -> None:
    view = TerminalView(sim, status_line=realtime)
    pacer = RealtimePacer(sim.cfg.simulation.time_scale) if realtime else None
    if sim.cfg.simulation.duration == 0 and not realtime:
        raise ConfigError("--mode fast needs a finite --duration")
    try:
        while not sim.finished():
            if pacer is not None:
                pacer.sleep_until(sim.next_sample_time)
            view.render(sim.tick())
    except KeyboardInterrupt:
        pass
    finally:
        view.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    if args.print_default_config:
        sys.stdout.write(default_config_text())
        return 0
    try:
        cfg = _apply_overrides(load_config(args.config), args)
        sim = Simulation(cfg)
        log.info(
            "loaded %s: regions=%s path=%s", cfg.source, list(cfg.regions), cfg.path.description
        )
        with ExitStack() as stack:
            if args.log_csv:
                fh = stack.enter_context(open(args.log_csv, "w", newline="", encoding="utf-8"))
                sim.listeners.append(CsvLogger(fh, list(cfg.regions)).write)
            if args.record or args.mode == "gui":
                from region_classifier.views.plot import LiveView

                view = LiveView(sim)
                if args.record:
                    seconds = cfg.simulation.duration or 60.0
                    view.record(args.record, seconds)
                    print(f"wrote {args.record} ({seconds:g} s simulated)")
                    print(f"Summary: {sim.score.summary()}")
                else:
                    view.run(cfg.simulation.time_scale)
            else:
                run_text(sim, realtime=args.mode == "terminal")
    except ConfigError as exc:
        print(f"region-sim: configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
