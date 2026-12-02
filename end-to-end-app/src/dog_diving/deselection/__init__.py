"""v5 automatic detection deselection."""

from .features_v5 import extract_clip_features_v5
from .v5_deselect import deselect_v5

__all__ = ["deselect_v5", "extract_clip_features_v5"]
