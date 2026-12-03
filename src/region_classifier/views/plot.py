"""Live matplotlib view: map, distance readings and a classification timeline.

matplotlib is an optional dependency (``pip install region-classifier[gui]``).
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from region_classifier.classifier import OUTSIDE
from region_classifier.geometry import bounding_box
from region_classifier.simulation import RealtimePacer, Simulation, Tick

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# Categorical slots in fixed order; Outside is a neutral grey, never a series hue.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17")
OUTSIDE_COLOR = "#9a9a9a"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit(
            "The GUI needs matplotlib: pip install 'region-classifier[gui]' "
            "(or run with --mode terminal)"
        ) from exc
    return plt


class LiveView:
    """Draws the simulation; call :meth:`run` (interactive) or :meth:`record` (file)."""

    def __init__(self, sim: Simulation, window: float = 30.0) -> None:
        plt = _require_matplotlib()
        from matplotlib.collections import LineCollection
        from matplotlib.lines import Line2D
        from matplotlib.patches import Polygon as MplPolygon

        self.sim = sim
        self.window = window
        regions = sim.cfg.regions
        self.colors = {n: SERIES_COLORS[i % len(SERIES_COLORS)] for i, n in enumerate(regions)}
        self.colors[OUTSIDE] = OUTSIDE_COLOR

        trail_len = int(sim.cfg.simulation.trail_seconds * sim.cfg.sensor.rate_hz) + 1
        self._trail: deque[tuple[tuple[float, float], str]] = deque(maxlen=trail_len)
        hist_len = int(window * sim.cfg.sensor.rate_hz * 1.3) + 1
        self._hist: deque[Tick] = deque(maxlen=hist_len)
        self._last: Tick | None = None

        plt.rcParams.update(
            {
                "font.size": 9,
                "axes.edgecolor": GRID,
                "axes.labelcolor": TEXT_SECONDARY,
                "xtick.color": TEXT_SECONDARY,
                "ytick.color": TEXT_SECONDARY,
                "axes.titlecolor": TEXT_PRIMARY,
                "axes.titlesize": 10,
                "axes.titleweight": "bold",
            }
        )
        self.fig: Figure = plt.figure(figsize=(13, 7), facecolor="white")
        self.fig.canvas.manager and self.fig.canvas.manager.set_window_title(
            "Region classifier - live"
        )
        gs = self.fig.add_gridspec(
            2,
            2,
            width_ratios=[1.3, 1],
            height_ratios=[1.6, 1],
            left=0.05,
            right=0.98,
            top=0.86,
            bottom=0.08,
            wspace=0.15,
            hspace=0.35,
        )
        self.ax_map = self.fig.add_subplot(gs[:, 0])
        self.ax_dist = self.fig.add_subplot(gs[0, 1])
        self.ax_tl = self.fig.add_subplot(gs[1, 1])

        # --- map -------------------------------------------------------------
        ax = self.ax_map
        for name, shape in regions.items():
            ax.add_patch(
                MplPolygon(
                    shape.outline(),
                    closed=True,
                    facecolor=self.colors[name],
                    alpha=0.14,
                    edgecolor=self.colors[name],
                    linewidth=2,
                )
            )
            cx = sum(p[0] for p in shape.outline()) / len(shape.outline())
            cy = sum(p[1] for p in shape.outline()) / len(shape.outline())
            ax.text(
                cx,
                cy,
                name,
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color=TEXT_SECONDARY,
                alpha=0.6,
            )
        route = sim.path.polyline()
        ax.plot([p[0] for p in route], [p[1] for p in route], color=GRID, lw=1, ls="--", zorder=1)
        self._trail_lc = LineCollection([], linewidths=2, zorder=3, capstyle="round")
        ax.add_collection(self._trail_lc)
        (self._fix_pt,) = ax.plot(
            [], [], "o", ms=8, mfc="none", mec=TEXT_SECONDARY, mew=1.2, zorder=4
        )
        (self._true_pt,) = ax.plot(
            [], [], "o", ms=8, color=TEXT_PRIMARY, mec="white", mew=2, zorder=5
        )
        xmin, xmax, ymin, ymax = bounding_box([*regions.values()])
        xs, ys = [p[0] for p in route], [p[1] for p in route]
        pad = 8
        ax.set_xlim(min(xmin, *xs) - pad, max(xmax, *xs) + pad)
        ax.set_ylim(min(ymin, *ys) - pad, max(ymax, *ys) + pad)
        ax.set_aspect("equal")
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        handles = [
            Line2D([], [], color=self.colors[n], lw=2, label=f"trail: classified {n}")
            for n in regions
        ]
        handles += [
            Line2D([], [], color=OUTSIDE_COLOR, lw=2, label="trail: classified Outside"),
            Line2D([], [], marker="o", ls="", color=TEXT_PRIMARY, label="true position"),
            Line2D([], [], marker="o", ls="", mfc="none", mec=TEXT_SECONDARY, label="GPS fix"),
        ]
        ax.legend(
            handles=handles,
            loc="lower left",
            fontsize=8,
            frameon=True,
            framealpha=0.9,
            edgecolor=GRID,
        )
        self._status = self.fig.text(
            0.05,
            0.945,
            "",
            fontsize=20,
            fontweight="bold",
            va="center",
            color="white",
            bbox={"boxstyle": "round,pad=0.4", "fc": OUTSIDE_COLOR, "ec": "none"},
        )
        self._info = self.fig.text(
            0.24, 0.945, "", fontsize=10, va="center", color=TEXT_SECONDARY, family="monospace"
        )

        # --- distances -------------------------------------------------------
        ax = self.ax_dist
        ax.set_title("Readings |d| (thin) vs. inferred signed distance (thick)", loc="left")
        ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
        ax.grid(color=GRID, lw=0.6)
        ax.set_ylabel("metres  (< 0 = inside)")
        ax.set_xlabel("time (s)")
        self._d_lines = {}
        self._s_lines = {}
        for n in regions:
            (self._d_lines[n],) = ax.plot(
                [], [], color=self.colors[n], lw=1, alpha=0.45, label=f"get_dist_{n.lower()}()"
            )
            (self._s_lines[n],) = ax.plot(
                [], [], color=self.colors[n], lw=2, label=f"signed estimate {n}"
            )
        ax.legend(loc="upper left", fontsize=7, ncol=2, frameon=False)

        # --- timeline --------------------------------------------------------
        ax = self.ax_tl
        ax.set_title("Run-time classification vs. ground truth", loc="left")
        self._tl_lc = LineCollection([], linewidths=18, capstyle="butt")
        ax.add_collection(self._tl_lc)
        ax.set_ylim(-0.6, 1.6)
        ax.set_yticks([0, 1], ["ground truth", "classified"])
        ax.set_xlabel("time (s)")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        self._plt = plt

    # ------------------------------------------------------------------ data

    def consume(self, ticks: Iterable[Tick]) -> None:
        for tick in ticks:
            self._trail.append((tick.true_position, tick.region))
            self._hist.append(tick)
            self._last = tick

    def redraw(self) -> None:
        tick = self._last
        if tick is None:
            return
        pts = list(self._trail)
        self._trail_lc.set_segments([[a[0], b[0]] for a, b in itertools.pairwise(pts)])
        self._trail_lc.set_color([self.colors[b[1]] for b in pts[1:]])
        self._true_pt.set_data([tick.true_position[0]], [tick.true_position[1]])
        if tick.measured_position is not None:
            self._fix_pt.set_data([tick.measured_position[0]], [tick.measured_position[1]])

        c = tick.classification
        label = "OUTSIDE" if c.region == OUTSIDE else f"IN {c.region}"
        self._status.set_text(f" {label} ")
        self._status.get_bbox_patch().set_facecolor(self.colors[c.region])
        sc = self.sim.score
        self._info.set_text(
            f"t = {tick.t:6.1f} s   speed {tick.speed:4.1f} m/s"
            f"{' (stopped)' if tick.stopped else '          '}   confidence {c.confidence:4.0%}\n"
            f"ground truth: {tick.truth:<8}  running accuracy {sc.accuracy:6.2%}"
            f"  (>{sc.margin:g} m from a boundary: {sc.clear_accuracy:6.2%})"
        )

        t1 = tick.t
        t0 = max(0.0, t1 - self.window)
        hist = [h for h in self._hist if h.t >= t0]
        ts = [h.t for h in hist]
        lo, hi = 0.0, 1.0
        for n in self.sim.cfg.regions:
            ds = [math.nan if (x := h.distances[n]) is None else x for h in hist]
            ss = [h.classification.signed_distance[n] for h in hist]
            self._d_lines[n].set_data(ts, ds)
            self._s_lines[n].set_data(ts, ss)
            finite = [v for v in ds + ss if math.isfinite(v)]
            if finite:
                lo, hi = min(lo, *finite), max(hi, *finite)
        self.ax_dist.set_xlim(t0, max(t0 + self.window, t1))
        span = max(hi - lo, 1.0)
        self.ax_dist.set_ylim(lo - 0.08 * span, hi + 0.08 * span)

        segs, cols = [], []
        for a, b in itertools.pairwise(hist):
            segs += [[(a.t, 1), (b.t, 1)], [(a.t, 0), (b.t, 0)]]
            cols += [self.colors[a.region], self.colors[a.truth]]
        self._tl_lc.set_segments(segs)
        self._tl_lc.set_color(cols)
        self.ax_tl.set_xlim(t0, max(t0 + self.window, t1))

    # ------------------------------------------------------------------ drivers

    def run(self, time_scale: float = 1.0) -> None:
        """Interactive real-time window; returns when the window is closed."""
        from matplotlib.animation import FuncAnimation

        pacer = RealtimePacer(time_scale)

        def frame(_: int) -> list[Any]:
            target = pacer.sim_now()
            if self.sim.cfg.simulation.duration > 0:
                target = min(target, self.sim.cfg.simulation.duration)
            self.consume(self.sim.ticks_until(target))
            self.redraw()
            return []

        self._anim = FuncAnimation(self.fig, frame, interval=40, cache_frame_data=False)
        self._plt.show()

    def record(self, path: str, seconds: float, fps: int = 10, dpi: int = 80) -> None:
        """Render ``seconds`` of simulated time to a GIF/MP4 (frames are still online)."""
        from matplotlib.animation import FFMpegWriter, PillowWriter

        writer = PillowWriter(fps=fps) if path.lower().endswith(".gif") else FFMpegWriter(fps=fps)
        with writer.saving(self.fig, path, dpi=dpi):
            frames = int(seconds * fps)
            for k in range(1, frames + 1):
                self.consume(self.sim.ticks_until(k / fps))
                self.redraw()
                writer.grab_frame()
        self._plt.close(self.fig)
