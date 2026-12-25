"""ZeroBounce-108 Integrated FastAPI Backend (Member A + Member B triage.py).
Runs 100% offline from data/hospitals_nh16.csv, data/corridor_points_2km.csv, and data/matrix.json.
Start: uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from triage import NOTES as HUB_NOTES
from triage import Patient, classify

DATA = Path("data")
OUT = Path("outputs")

# Matches zerobounce.py assumptions (+ mild tier for minor triage cases)
PRIOR = {
    "severe":   {"L1": (0.97, 0.95), "L2": (0.80, 0.65), "DH": (0.50, 0.30), "H": (0.30, 0.20), "CHC": (0.10, 0.05), "PHC": (0.02, 0.01)},
    "moderate": {"L1": (0.98, 0.96), "L2": (0.92, 0.84), "DH": (0.75, 0.55), "H": (0.60, 0.45), "CHC": (0.40, 0.22), "PHC": (0.15, 0.05)},
    "mild":     {"L1": (0.99, 0.98), "L2": (0.98, 0.95), "DH": (0.95, 0.88), "H": (0.90, 0.80), "CHC": (0.85, 0.68), "PHC": (0.75, 0.45)},
}
DOOR = {"L1": (12, 18), "L2": (16, 24), "DH": (22, 35), "H": (22, 35), "CHC": (28, 42), "PHC": (30, 45)}
HANDOVER = 25.0
HALF_LIFE_H = 6.0

# Maps Member B's clinical triage categories -> router severity levels
TRIAGE_TO_SEVERITY = {
    "head": "severe",
    "unstable": "severe",
    "major": "moderate",
    "minor": "mild",
}

app = FastAPI(title="ZeroBounce-108 API", version="2.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if OUT.exists():
    app.mount("/maps", StaticFiles(directory=str(OUT)), name="maps")

# Load verified artifacts once on startup
PTS = pd.read_csv(DATA / "corridor_points_2km.csv")
HOS = pd.read_csv(DATA / "hospitals_nh16.csv")
MAT = json.loads((DATA / "matrix.json").read_text(encoding="utf-8"))
P2H = np.array(MAT["p2h"], dtype=float)
BACK = np.array(MAT["back"], dtype=float)

if P2H.shape != (len(PTS), len(HOS)):
    raise RuntimeError(
        f"Matrix shape {P2H.shape} does not match corridor ({len(PTS)}) x hospitals ({len(HOS)}). "
        "Re-run `python zerobounce.py` first."
    )

TRAUMA_IDX = [i for i, t in enumerate(HOS["tier"]) if t in ("L1", "L2")]

# In-memory live state: ER 1-tap heartbeats & MIST pre-arrival queue
HEARTBEATS: dict[int, dict] = {}
MIST_PACKETS: list[dict] = []


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(h))


def age_now(hb: dict) -> float:
    since = datetime.now(timezone.utc) - datetime.fromisoformat(hb["updated_at"])
    return hb["age_hours"] + since.total_seconds() / 3600.0


def warnings_for_hospital(name: str, verified: str) -> list[str]:
    warnings = []
    if name in HUB_NOTES:
        warnings.append(HUB_NOTES[name])
    elif "ashwini" in name.lower() and "Ashwini Hospital Cuttack" in HUB_NOTES:
        warnings.append(HUB_NOTES["Ashwini Hospital Cuttack"])
    if str(verified).lower() == "partial":
        warnings.append("Partially verified facility: call ahead and plan onward transfer if needed.")
    return warnings


def effective_capability(h_idx: int, severity: str, shift_i: int) -> tuple[float, float, str]:
    tier = HOS.loc[h_idx, "tier"]
    if HOS.loc[h_idx, "verified"] == "partial" and severity != "mild":
        tier = "DH"
    prior = PRIOR[severity][tier][shift_i]
    hb = HEARTBEATS.get(h_idx)
    if not hb:
        return prior, 0.0, "No live heartbeat (using tier prior)"
    age = age_now(hb)
    c = 0.5 ** (age / HALF_LIFE_H)
    p_cap = c * hb["reported_capable"] + (1.0 - c) * prior
    if tier not in ("L1", "L2"):
        p_cap = min(p_cap, prior)  # "ready" heartbeat cannot upgrade a non-trauma facility
    note = f"Heartbeat {'OPEN' if hb['reported_capable'] else 'DOWN'} ({age:.1f}h ago, c={c:.2f})"
    return p_cap, c, note


def compute_route(lat: float, lon: float, severity: str, shift: str, allowed: set | None = None) -> dict:
    dists = haversine_km(lat, lon, PTS["lat"].values, PTS["lon"].values)
    pt_idx = int(np.argmin(dists))
    if float(dists[pt_idx]) > 5.0:
        raise HTTPException(
            status_code=400,
            detail=f"Location is {dists[pt_idx]:.1f} km from the NH-16 Khordha-Bhadrak corridor (max 5.0 km supported in this PoC).",
        )
    snap_km = float(PTS.loc[pt_idx, "km_marker"])
    shift_i = 0 if shift == "day" else 1

    evaluated = []
    for h_idx, r in HOS.iterrows():
        tier = r["tier"]
        verified = str(r.get("verified", "no"))
        t_drive = float(P2H[pt_idx, h_idx])
        t_door = float(DOOR[tier][shift_i])
        t_second = HANDOVER + float(BACK[h_idx]) + float(DOOR["L1"][shift_i])
        p_cap, conf_c, note = effective_capability(h_idx, severity, shift_i)
        p_bounce = 1.0 - p_cap
        expected_min = t_drive + t_door + p_bounce * t_second

        evaluated.append(
            {
                "hospital_idx": int(h_idx),
                "name": r["name"],
                "tier": tier,
                "verified": verified,
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "drive_min": round(t_drive, 1),
                "door_min": round(t_door, 1),
                "bounce_prob": round(p_bounce, 3),
                "confidence_c": round(conf_c, 2),
                "expected_definitive_min": round(expected_min, 1),
                "call_ahead_flag": bool(conf_c < 0.5),
                "status_note": note,
                "facility_warnings": warnings_for_hospital(r["name"], verified),
            }
        )

    nearest = min(evaluated, key=lambda x: x["drive_min"])
    nearest_trauma = min([x for x in evaluated if x["hospital_idx"] in TRAUMA_IDX], key=lambda x: x["drive_min"])
    pool = [x for x in evaluated if allowed is None or x["verified"].strip().lower() in allowed]
    if not pool:
        raise HTTPException(503, "No hospitals match the required verification level for this triage category.")
    ranked = sorted(pool, key=lambda x: x["expected_definitive_min"])
    best = ranked[0]

    return {
        "snapped_corridor_km": snap_km,
        "snap_offset_km": round(float(dists[pt_idx]), 2),
        "severity": severity,
        "shift": shift,
        "recommendation": best,
        "baselines": {
            "nearest_hospital": nearest,
            "nearest_trauma_l1_l2": nearest_trauma,
        },
        "minutes_saved_vs_nearest": round(nearest["expected_definitive_min"] - best["expected_definitive_min"], 1),
        "minutes_saved_vs_nearest_trauma": round(nearest_trauma["expected_definitive_min"] - best["expected_definitive_min"], 1),
        "top_3_options": ranked[:3],
        "emt_advisory": "EMT makes final transport decision. Call ahead if confidence < 0.50.",
    }


class RouteRequest(BaseModel):
    lat: float = Field(..., example=20.7030)
    lon: float = Field(..., example=86.1130)
    severity: Literal["mild", "moderate", "severe"] = "severe"
    shift: Literal["day", "night"] = "night"


class TriageRouteRequest(BaseModel):
    lat: float = Field(..., example=20.7030)
    lon: float = Field(..., example=86.1130)
    shift: Literal["day", "night"] = "night"
    gcs: int | None = Field(None, ge=3, le=15)
    sbp: int | None = Field(None, ge=0, le=300)
    rr: int | None = Field(None, ge=0, le=80)
    spo2: int | None = Field(None, ge=0, le=100)
    unequal_pupils: bool = False
    major_injury: bool = False


class HeartbeatRequest(BaseModel):
    hospital_idx: int = Field(..., ge=0)
    reported_capable: Literal[0, 1]
    age_hours: float = Field(0.0, ge=0.0, le=72.0)


class MistPacketRequest(BaseModel):
    hospital_idx: int = Field(..., ge=0)
    eta_min: float
    severity: Literal["mild", "moderate", "severe"]
    time_of_injury_iso: str | None = None  # None means not recorded
    mechanism: str
    injuries: str
    signs: str
    treatment_given: str


@app.get("/api/hospitals")
def list_hospitals():
    rows = []
    for idx, r in HOS.iterrows():
        hb = HEARTBEATS.get(idx)
        c = round(0.5 ** (age_now(hb) / HALF_LIFE_H), 2) if hb else 0.0
        rows.append(
            {
                "hospital_idx": int(idx),
                "name": r["name"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "tier": r["tier"],
                "verified": str(r.get("verified", "no")),
                "heartbeat": hb,
                "confidence_c": c,
                "facility_warnings": warnings_for_hospital(r["name"], str(r.get("verified", "no"))),
            }
        )
    return {"count": len(rows), "hospitals": rows}


@app.post("/api/heartbeat")
def update_heartbeat(req: HeartbeatRequest):
    if req.hospital_idx >= len(HOS):
        raise HTTPException(404, "Invalid hospital_idx")
    HEARTBEATS[req.hospital_idx] = {
        "reported_capable": req.reported_capable,
        "age_hours": req.age_hours,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    c = round(0.5 ** (req.age_hours / HALF_LIFE_H), 3)
    return {
        "hospital": HOS.loc[req.hospital_idx, "name"],
        "tier": HOS.loc[req.hospital_idx, "tier"],
        "reported_capable": req.reported_capable,
        "age_hours": req.age_hours,
        "confidence_c": c,
    }


@app.delete("/api/heartbeat")
def reset_heartbeats():
    HEARTBEATS.clear()
    return {"status": "all heartbeats cleared"}


@app.post("/api/route")
def recommend_route(req: RouteRequest):
    return compute_route(req.lat, req.lon, req.severity, req.shift)


@app.post("/api/triage-route")
def triage_and_route(req: TriageRouteRequest):
    patient = Patient(
        lat=req.lat,
        lon=req.lon,
        gcs=req.gcs,
        sbp=req.sbp,
        rr=req.rr,
        spo2=req.spo2,
        unequal_pupils=req.unequal_pupils,
        major_injury=req.major_injury,
    )
    try:
        triage_category = classify(patient)
    except ValueError as exc:
        raise HTTPException(422, str(exc))

    severity = TRIAGE_TO_SEVERITY[triage_category]
    allowed = {"yes"} if triage_category in ("head", "major") else None
    result = compute_route(req.lat, req.lon, severity, req.shift, allowed)
    result["triage_category"] = triage_category
    if triage_category == "unstable" and result["recommendation"]["drive_min"] > 30:
        result["emt_advisory"] = (
            "UNSTABLE patient with >30 min drive: consider airway/bleeding stabilisation at nearest facility, "
            "then transfer with MIST pre-alert."
        )
    return result


@app.post("/api/mist")
def send_mist_packet(req: MistPacketRequest):
    if req.hospital_idx >= len(HOS):
        raise HTTPException(404, "Invalid hospital_idx")
    prep = (
        ["Clear CT / Trauma Bay", "Alert Surgery & Anaesthesia On-Call", "Check Blood Storage / Cross-Match"]
        if req.severity == "severe"
        else ["Prepare Trauma Bed & Ortho Review", "Ready X-Ray / FAST Ultrasound"]
        if req.severity == "moderate"
        else ["Standard Casualty Bay Assessment"]
    )
    packet = {
        "packet_id": f"MIST-{len(MIST_PACKETS)+1:03d}",
        "received_at_utc": datetime.now(timezone.utc).isoformat(),
        "destination_hospital": HOS.loc[req.hospital_idx, "name"],
        "destination_tier": HOS.loc[req.hospital_idx, "tier"],
        "er_prep_checklist": prep,
        **req.model_dump(),
    }
    MIST_PACKETS.insert(0, packet)
    return packet


@app.get("/api/mist")
def list_mist_packets():
    return {"count": len(MIST_PACKETS), "packets": MIST_PACKETS[:20]}


@app.get("/api/proofs")
def get_simulation_proofs():
    return {
        "summary": pd.read_csv(OUT / "summary.csv").to_dict(orient="records"),
        "what_if_upgrades": pd.read_csv(OUT / "what_if_upgrades.csv").to_dict(orient="records"),
        "stress_test": pd.read_csv(OUT / "stress_test.csv").to_dict(orient="records"),
    }