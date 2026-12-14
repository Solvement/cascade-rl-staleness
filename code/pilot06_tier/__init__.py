"""e535c alternate final slot. No provisioning or change to the A5000 replay path."""

from datetime import datetime, timezone
from pilot06_fresh import LIMIT

OPEN = datetime(2026, 12, 14, 15, 30, 42, tzinfo=timezone.utc).timestamp()
END = datetime(2026, 12, 17, tzinfo=timezone.utc).timestamp()
FREEZE = 17.50
PRIOR = 1.3293662187
BIND = 90
MODELS = {
    "RTX A5000": ("NVIDIA RTX A5000", 24),
    "RTX 3090": ("NVIDIA GeForce RTX 3090", 24),
    "A40": ("NVIDIA A40", 48),
}
ORIGINAL_PACKAGE = "e9d81005948bc585f7f77e799b64fcd3201e1221f912d093cec1decf8be29e9b"
RETIRED = "0bb5872c820247d864b4738f5f58776dc0df4cc094b3cab94cc4e8144cf836e6"
__all__ = ["LIMIT"]
