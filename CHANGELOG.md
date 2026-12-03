# Changelog

## 1.0.0

- Gaussian-sum (multi-hypothesis) signed-distance tracker with ridge/corner
  manoeuvre model, outlier gating, hysteresis, inradius self-correction and
  mutual exclusion of disjoint regions.
- Realistic motion (variable speed, cornering limits, stops, lateral drift) and
  GPS error model (bias drift, white noise, dropouts, multipath outliers).
- TOML scenario configuration with validation; circle, rectangle, regular
  polygon and arbitrary simple polygon regions; waypoint and Lissajous routes.
- Live matplotlib view, live terminal view, fast headless mode, GIF recording,
  CSV logging.
