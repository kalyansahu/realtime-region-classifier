# Region Classifier: real-time 2D region classification

A GPS sensor moves in 2D across two disjoint regions, **A** and **B**, or
outside both. The only inputs are `get_dist_a()` and `get_dist_b()`: two
zero-argument functions that return the **unsigned** shortest distance from
the current fix to each region's boundary. At every sample the engine reports
`current_region`: **In A**, **In B** or **Outside**. It works online, with no
look-ahead and no post-processing.

![Live demo](docs/demo.gif)

*Left: the regions, the route, and the trail colored by the **run-time**
classification. Top right: the raw readings `|d|` (thin) and the signed
distance the algorithm infers from them (thick). Bottom right: classification
vs. ground truth. The ground truth is only used for scoring and the classifier
never sees it.*

---

## Contents

- [Quick start](#quick-start)
- [The core problem and how it is solved](#the-core-problem-and-how-it-is-solved)
- [Results](#results)
- [Configuring scenarios](#configuring-scenarios)
- [Using the classifier in your own code](#using-the-classifier-in-your-own-code)
- [Project layout](#project-layout)
- [Development](#development)
- [Known limitations](#known-limitations)

## Quick start

```bash
git clone https://github.com/kalyansahu/realtime-region-classifier.git
cd region-classifier
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[gui]"

region-sim                          # live window, real time, default scenario
region-sim --mode terminal          # live status line in the terminal (no GUI needed)
region-sim --mode fast -d 600       # 10 simulated minutes as fast as possible
region-sim -c examples/city_drive.toml --time-scale 3   # another scenario, 3x speed
```

| Option | Meaning |
|---|---|
| `-c, --config FILE` | Scenario TOML file (default: built-in, see `--print-default-config`) |
| `-m, --mode {gui,terminal,fast}` | Live plot, live text, or unpaced headless run |
| `-d, --duration SEC` | Simulated seconds to run (`0` = until you stop it) |
| `-t, --time-scale X` | Speed-up relative to real time |
| `-s, --seed N` | Reproducible random seed |
| `--record demo.gif` | Render the live view to a GIF/MP4 instead of opening a window |
| `--log-csv ticks.csv` | Write every sample (readings, estimate, truth) to CSV |

`python -m region_classifier ...` works the same way. The classifier and the
simulation core are pure Python with **zero runtime dependencies**. matplotlib
is only needed for the GUI (`pip install .` alone gives you the terminal and fast modes).

Terminal mode prints a live status line and a log of transitions. A wrong label shows the ground truth beside it; here the exit from B was reported about a metre early, within the GPS error:

```text
[     9.0s] Outside -> A  p=1.00
[    16.2s] A -> Outside  p=1.00
[    24.4s] Outside -> B  p=1.00
[    40.1s] B -> Outside  p=0.95  (truth: B)
t=   76.6s  OUTSIDE  p=1.00  d_A=  32.4  d_B=  33.2  v= 7.5 m/s  acc=98.18%
```

## The core problem and how it is solved

### Why it isn't trivial

`get_dist_a()` returning `3.0` can mean *3 m inside A* or *3 m outside A*.
**The sign is the very thing we need, and it is never measured.** Inside or
outside has to be inferred from how the distance changes over time, while the
readings are noisy, sometimes missing and occasionally wrong, and the sensor's
speed keeps changing.

### The key observation

Let `s(t)` be the *signed* distance (negative inside). The sensor reports
`d(t) = |s(t)|`.

```text
   crossing the boundary                 approaching, then turning away
   d                                     d
   │\        /   sharp V touching 0,    │\         /   rounded U: the rate
   │ \      /    the rate carries       │ \       /    slows down through
   │  \    /     straight through       │  `.___.´     zero, same side
   │   \  /                             │
   └────\/──────── t                    └──────────────── t
```

A distance-to-boundary field has **no convex kinks except on the boundary
itself**, so "momentum carries through zero" is exactly the signature of a
crossing. Turning that into a robust estimator:

### The algorithm: a small multi-hypothesis (Gaussian-sum) filter per region

1. **State.** Each region gets a tracker of `x = [s, ds/dt]` with a
   constant-velocity Kalman model. Its process noise comes from a physical
   bound on how fast the speed toward or away from the boundary can change
   (braking, accelerating, turning), so non-constant speed is part of the model.
2. **Sign branching.** A reading `d` is consistent with two measurements,
   `+d` and `−d`. Each hypothesis is updated with both, and each child is
   weighted by its Kalman likelihood. Far from the boundary the wrong-sign
   child is negligible and gets pruned immediately, so the filter is a plain
   Kalman filter. Near the boundary both survive for a few samples, and the
   *following* readings decide: a branch that needs an implausible acceleration
   loses weight.
3. **Ridge branch.** The distance field also has *concave* kinks, along the
   medial axis. Cutting the corner of a rectangle makes `ds/dt` reverse
   abruptly a few metres inside. A low-prior "rate reverses" manoeuvre branch
   keeps that from being read as a crossing.
4. **Hysteresis.** The reported label flips only when the other side is more
   probable **and** the estimate is `hysteresis` metres past the boundary
   (default `2 × noise_std`). Jitter while parked on a boundary cannot make the
   label flicker.
5. **Outlier gating.** A reading that fits no hypothesis, such as a multipath
   jump, is rejected. After `reset_after_misses` consecutive rejections the
   track re-initialises, which covers cases like coming out of a tunnel.
6. **Missing fixes** (`None`/NaN) trigger prediction only.
7. **Geometry self-correction.** The tracker knows each region's inradius.
   Any reading deeper than that *proves* the sensor is outside, so inside
   branches are dropped. This bounds how long any unobservable mistake can
   last (see [limitations](#known-limitations)).
8. **Mutual exclusion.** A and B are disjoint, so if both trackers claim
   "inside", the one with weaker evidence is forced outside.

Each update costs `O(regions × max_hypotheses)` (at most 8 tiny 2×2 Kalman
updates per region) and keeps no history buffers, so it fits easily on an
embedded target. `Classification.confidence` exposes the posterior probability
of the reported state, so downstream logic can tell a confident answer from a
coin-flip.

### What makes the simulation realistic

| Aspect | Model |
|---|---|
| Speed | Has an average (`mean_speed`) but is **not constant**: Ornstein–Uhlenbeck cruise-speed wander, braking for curves (`v ≤ √(a_lat/κ)`), random full stops (lights, queues), and rate-limited acceleration and braking |
| Route | Closed parametric curve re-parameterised by arc length: a spline through waypoints, or a Lissajous figure |
| Lateral drift | A smooth 2nd-order random process, so laps differ and the position has no teleporting jitter |
| GPS | Slowly drifting bias (Gauss–Markov), white noise, dropped fixes, rare multipath outliers of tens of metres |
| Timing | Nominal 10 Hz with ±10 % jitter. Real time is paced against the wall clock |

## Results

`python scripts/benchmark.py` runs each scenario for 5 seeds × 20 simulated
minutes. The **oracle** column is a classifier that is *given* the true sign of
the measured distance: the ceiling set by GPS noise alone.

| Scenario | Accuracy (all) | Accuracy (>2 m from boundary) | Oracle (all / >2 m) | Transitions reported / true |
|---|---|---|---|---|
| default (circle + L-shape) | 97.27% | 98.68% | 98.95% / 99.92% | 395 / 363 |
| warehouse_yard (robot) | 96.58% | 97.85% | 99.24% / 99.96% | 113 / 99 |
| city_drive (car) | 99.21% | 99.60% | 99.61% / 99.92% | 140 / 134 |

Most of the remaining errors sit within a couple of metres of a boundary,
where GPS error alone (bias up to ~2 m) makes the truth uncertain, plus the
fundamentally unobservable cases described below.

## Configuring scenarios

Regions, route, motion, sensor and classifier tuning all live in a **TOML
file**. Nothing is hard-coded in the script. Start from the built-in scenario:

```bash
region-sim --print-default-config > my_scenario.toml
region-sim --config my_scenario.toml #this config file can be used by users.
```

```toml
[regions.A]                 # any number of named, disjoint regions
shape = "circle"
center = [-40.0, 0.0]
radius = 20.0

[regions.B]                 # concave shapes are fine
shape = "polygon"
vertices = [[25, -25], [65, -25], [65, -5], [45, -5], [45, 25], [25, 25]]

[path]
type = "waypoints"          # or "lissajous"
waypoints = [[-85, -35], [-40, -5], [35, 6], [55, -15], [85, -15], [20, 42]]

[motion]
mean_speed = 6.0            # m/s average; actual speed varies around it
stops_per_minute = 0.6

[sensor]
rate_hz = 10.0
noise_std = 0.4
```

| Shape | Keys |
|---|---|
| `circle` | `center`, `radius` |
| `rectangle` | `center`, `width`, `height`, `rotation_deg` (optional) |
| `regular_polygon` | `center`, `radius`, `sides`, `rotation_deg` (optional) |
| `polygon` | `vertices` (simple polygon, convex or concave) |

Validation is strict, so mistakes fail fast with a clear message: unknown keys
(typos), overlapping regions, self-intersecting polygons, out-of-range
parameters, and an `initial_region` that doesn't exist. Example:

```text
$ region-sim -c bad.toml
region-sim: configuration error: regions 'A' and 'B' overlap; regions must be disjoint
```

Classifier keys you leave out are derived from the sensor and motion sections,
the way an engineer would set them from the hardware spec. Two more scenarios
are in [`examples/`](examples/).

## Using the classifier in your own code

The classifier depends only on zero-argument distance readers and a clock. It
does not import the geometry or simulation modules (a test enforces this).

```python
from region_classifier import RegionClassifier, TrackerConfig

clf = RegionClassifier(
    {"In A": get_dist_a, "In B": get_dist_b},            # sensor functions
    TrackerConfig(noise_std=0.5, max_normal_accel=6.0, max_speed=15.0),
    max_inside_depth={"A": 20.0, "B": 11.7},       # optional: inradius of each region
    initial_region="Outside",
)

while True:                                        # at sensor rate
    result = clf.step()                            # reads sensors + time.monotonic()
    print(result.region, f"{result.confidence:.0%}")
```

`clf.update(t, {"A": d_a, "B": d_b})` does the same with explicit
timestamps and readings, which is useful for replaying logs. The geometry
helpers can compute `max_inside_depth` for you, for example
`Polygon(...).max_inside_depth`.

## Project layout

```text
src/region_classifier/
├── classifier.py      # the algorithm (pure, no geometry or simulation imports)
├── geometry.py        # shapes: exact distance-to-boundary, containment, inradius, overlap
├── motion.py          # arc-length paths + realistic variable-speed mover
├── sensor.py          # GPS error model + zero-argument get_dist_* readers
├── simulation.py      # wires world -> sensor -> classifier, scoring, real-time pacing
├── config.py          # TOML loading and validation
├── default.toml       # built-in scenario
├── cli.py             # `region-sim` entry point
└── views/             # live matplotlib and terminal renderers
tests/                 # 100+ tests: geometry, tracker behaviour, config, end-to-end, CLI
examples/              # extra scenarios
scripts/benchmark.py   # reproduces the results table
```

```mermaid
flowchart LR
    M[Mover<br/>true pose] --> G[GpsReceiver<br/>noisy fix] --> S[DistanceSensor]
    S -- "get_dist_a()" --> C[RegionClassifier]
    S -- "get_dist_b()" --> C
    C --> V[Live view / log]
    M -. ground truth, scoring only .-> V
```

## Development

```bash
pip install -e ".[dev]"
pytest --cov          # tests + coverage (~95 %)
ruff check . && ruff format --check .
mypy                  # strict mode
```

CI (GitHub Actions) runs lint, strict type-checking, and the test suite on
Python 3.11 to 3.13 on Linux, plus Windows and macOS. It also checks that the
package installs and runs with no optional dependencies.

## Known limitations

These follow from the problem itself, not from the implementation:

- **A U-turn exactly on the boundary is the mirror image of a crossing.**
  Both produce the same `|s(t)|`, so no algorithm can tell them apart from
  distances alone. Parking on the line and then leaving is the same case. The
  filter picks the physically more plausible option, confidence drops toward
  50 %, and the inradius constraint corrects any error once the sensor is
  deeper than the region allows.
- **Very thin regions** (narrower than the distance travelled per fix plus
  noise) cannot be resolved reliably. The config loader warns about them.
- **Near a boundary the truth itself is uncertain**, within the GPS error.
  That is why the results table reports accuracy both overall and for samples
  more than 2 m from a boundary.
- The start-up state (`initial_region`) is an input. From a single distance
  reading it can only be inferred when the reading is deeper than the region's
  inradius.

## License

[KALYAN](LICENSE)