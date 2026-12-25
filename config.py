"""Shared configuration and model constants for ZeroBounce-108.
Single source of truth imported by both zerobounce.py (simulation) and api.py (live backend).
NOTE: Capability priors and door/handover times are team-chosen simulation assumptions,
not measured hospital readiness rates.
"""
from pathlib import Path

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
UI_DIR = Path("ui")

CONFIG_VERSION = "2.3"

# Probability a facility can definitively treat the patient: (day, night)
PRIOR = {
    "severe":   {"L1": (0.97, 0.95), "L2": (0.80, 0.65), "DH": (0.50, 0.30), "H": (0.30, 0.20), "CHC": (0.10, 0.05), "PHC": (0.02, 0.01)},
    "moderate": {"L1": (0.98, 0.96), "L2": (0.92, 0.84), "DH": (0.75, 0.55), "H": (0.60, 0.45), "CHC": (0.40, 0.22), "PHC": (0.15, 0.05)},
    "mild":     {"L1": (0.99, 0.98), "L2": (0.98, 0.95), "DH": (0.95, 0.88), "H": (0.90, 0.80), "CHC": (0.85, 0.68), "PHC": (0.75, 0.45)},
}

# Expected door-to-decision/stabilisation time in minutes: (day, night)
DOOR = {
    "L1":  (12, 18),
    "L2":  (16, 24),
    "DH":  (22, 35),
    "H":   (22, 35),
    "CHC": (28, 42),
    "PHC": (30, 45),
}

HANDOVER_MIN = 25.0          # minutes lost before a secondary transfer leaves
HALF_LIFE_H = 6.0            # hours; router's trust in a hospital heartbeat halves
GAP_MIN = 60                 # Golden-Hour threshold for gap-map reporting
STABILISE_IF_OVER_MIN = 30   # unstable patient threshold for two-stage stabilise advice
CORRIDOR_MAX_OFFSET_KM = 5.0 # geofence around NH-16 corridor points

BASIC_TIERS = ("DH", "CHC", "H")
NOT_GENERAL = ("child", "kids", "women", "maternity", "eye", "cancer", "dispensary", "phc")

TRIAGE_TO_SEVERITY = {
    "head": "severe",
    "unstable": "severe",
    "major": "moderate",
    "minor": "mild",
}

# Sensitivity sweep for DHH Jajpur night-shift upgrade:
# 0.65 = baseline L2 night prior, 0.80 = strengthened L2, 0.92 = dedicated 24x7 trauma unit
UPGRADE_NIGHT_PROBS = (0.65, 0.80, 0.92)
DEFAULT_UPGRADE_NIGHT_PROB = 0.92
