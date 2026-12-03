"""Real-time 2D region classification from unsigned distance-to-boundary readings."""

from region_classifier.classifier import (
    OUTSIDE,
    Classification,
    RegionClassifier,
    SignedDistanceTracker,
    TrackerConfig,
)

__all__ = [
    "OUTSIDE",
    "Classification",
    "RegionClassifier",
    "SignedDistanceTracker",
    "TrackerConfig",
]
__version__ = "1.0.0"
