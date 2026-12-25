"""ZeroBounce-108 routing PROTOTYPE. The thresholds are not clinically validated."""
import csv
import math
from dataclasses import dataclass
from pathlib import Path

HUBS_CSV = Path(__file__).parent / "data" / "hubs.csv"
L1_EXTRA_KM = 10  # major trauma: accept this much extra distance to reach an L1

NOTES = {
    "AIIMS Bhubaneswar": "Night CT staffing not confirmed.",
    "SCB Medical College Cuttack": "CALL FIRST: Trauma ICU relocated after March 2026 fire.",
    "Capital Hospital Bhubaneswar": "Stabilisation only: no confirmed neurosurgery or neuro ICU.",
    "Ashwini Hospital Cuttack": "CALL FIRST: PM-JAY, night CT and map pin not confirmed.",
}


@dataclass
class Patient:
    lat: float
    lon: float
    gcs: int | None = None      # 3-15
    sbp: int | None = None      # systolic BP, mmHg
    rr: int | None = None       # breaths per minute
    spo2: int | None = None     # %
    unequal_pupils: bool = False
    major_injury: bool = False  # e.g. pelvis, long bones, chest, abdomen


def load_hubs(path=HUBS_CSV):
    with open(path, newline="", encoding="utf-8") as f:
        hubs = list(csv.DictReader(f))
    for h in hubs:
        if h["verified"] not in {"yes", "partial", "no"}:
            raise ValueError(f"{h['name']}: bad verified value {h['verified']!r}")
        h["lat"], h["lon"] = float(h["lat"]), float(h["lon"])
    return hubs


def km(lat1, lon1, lat2, lon2):
    """Straight-line distance, not road distance."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def classify(p):
    if p.gcs is not None and not 3 <= p.gcs <= 15:
        raise ValueError("GCS must be between 3 and 15")
    # Unknown GCS is treated as a possible head injury.
    if p.gcs is None or p.gcs <= 13 or p.unequal_pupils:
        return "head"
    unstable = ((p.sbp is not None and p.sbp < 90)
                or (p.rr is not None and not 10 <= p.rr <= 29)
                or (p.spo2 is not None and p.spo2 < 90))
    if unstable:
        return "unstable"
    return "major" if p.major_injury else "minor"


def route(p, hubs=None):
    hubs = load_hubs() if hubs is None else hubs
    category = classify(p)
    # Head and major trauma need a 'yes' hub. Others may use a 'partial' one.
    allowed = {"yes"} if category in {"head", "major"} else {"yes", "partial"}
    ranked = sorted(
        ((km(p.lat, p.lon, h["lat"], h["lon"]), h) for h in hubs if h["verified"] in allowed),
        key=lambda pair: pair[0],
    )
    if not ranked:
        return {"category": category, "hub": None, "km": None,
                "warnings": ["No suitable hub. Call 108 control."]}
    distance, hub = ranked[0]
    if category == "major":
        for d, h in ranked:
            if h["tier"] == "L1" and d <= ranked[0][0] + L1_EXTRA_KM:
                distance, hub = d, h
                break
    warnings = [NOTES[hub["name"]]] if hub["name"] in NOTES else []
    if hub["verified"] == "partial":
        warnings.append("Plan onward transfer.")
    return {"category": category, "hub": hub["name"], "km": round(distance, 1),
            "warnings": warnings}


if __name__ == "__main__":
    print(route(Patient(lat=20.261, lon=85.822, gcs=7, sbp=110, rr=18, spo2=96)))
