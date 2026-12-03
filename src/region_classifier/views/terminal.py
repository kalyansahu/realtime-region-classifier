"""Plain-terminal live view: one in-place status line plus a transition log."""

from __future__ import annotations

import sys
from typing import TextIO

from region_classifier.classifier import OUTSIDE
from region_classifier.simulation import Simulation, Tick

_COLORS = ("\033[1;34m", "\033[1;33m", "\033[1;36m", "\033[1;35m", "\033[1;32m")
_GREY, _RED, _RESET = "\033[37m", "\033[31m", "\033[0m"


class TerminalView:
    """Renders ticks as text. Colour is used only when writing to a TTY."""

    def __init__(
        self,
        sim: Simulation,
        stream: TextIO | None = None,
        color: bool | None = None,
        status_line: bool = True,
    ) -> None:
        self.sim = sim
        self.out = stream or sys.stdout
        self.color = self.out.isatty() if color is None else color
        self.status_line = status_line and self.out.isatty()
        self._palette = {n: _COLORS[i % len(_COLORS)] for i, n in enumerate(sim.cfg.regions)}
        self._palette[OUTSIDE] = _GREY

    def _c(self, text: str, code: str) -> str:
        return f"{code}{text}{_RESET}" if self.color else text

    def label(self, region: str) -> str:
        text = "OUTSIDE " if region == OUTSIDE else f"IN {region:<5}"
        return self._c(text, self._palette.get(region, ""))

    def render(self, tick: Tick) -> None:
        c = tick.classification
        if c.changed:
            if self.status_line:
                self.out.write("\r\033[K")
            truth = "" if tick.correct else self._c(f"  (truth: {tick.truth})", _RED)
            self.out.write(
                f"[{tick.t:8.1f}s] {c.previous_region} -> "
                f"{self._c(c.region, self._palette[c.region])}"
                f"  p={c.confidence:.2f}{truth}\n"
            )
        if self.status_line:
            dists = "  ".join(
                f"d_{n}={'  --  ' if d is None else f'{d:6.1f}'}" for n, d in tick.distances.items()
            )
            status = (
                f"\r\033[Kt={tick.t:7.1f}s  {self.label(c.region)} p={c.confidence:.2f}  "
                f"{dists}  v={tick.speed:4.1f} m/s{' (stopped)' if tick.stopped else ''}  "
                f"acc={self.sim.score.accuracy:6.2%}"
            )
            self.out.write(status)
        self.out.flush()

    def close(self) -> None:
        if self.status_line:
            self.out.write("\n")
        self.out.write(f"Summary: {self.sim.score.summary()}\n")
        self.out.flush()
