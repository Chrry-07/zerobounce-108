"""ZeroBounce-108 FastAPI Backend (Member A).
Runs 100% offline from data/hospitals_nh16.csv, data/corridor_points_2km.csv, and data/matrix.json.
Start: uvicorn api:app --reload
Interactive docs for Member B integration: http://127.0.0.1:8000/docs
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

DATA = Path("data")
OUT = Path("outputs")

# Matches zerobounce.py assumptions (+ mild tier so Member B's 3-level triage plugs in cleanly)
PRIOR = {
    "severe":   {"L1": (0.97, 0.95), "L2": (0.80, 0.65), "DH": (0.50, 0.30), "H": (0.30, 0.20), "CHC": (0.10, 0.05), "PHC": (0.02, 0.01)},
    "moderate": {"L1": (0.98, 0.96), "L2": (0.92, 0.84), "DH": (0.75, 0.55), "H": (0.60, 0.45), "CHC": (0.40, 0.22), "PHC": (0.15, 0.05)},
    "mild":     {"L1": (0.99, 0.98), "L2": (0.98, 0.95), "DH": (0.95, 0.88), "H": (0.90, 0.80), "CHC": (0.85, 0.68), "PHC": (0.75, 0.45)},
}
DOOR = {"L1": (12, 18), "L2": (16, 24), "DH": (22, 35), "H": (22, 35), "CHC": (28, 42), "PHC": (30, 45)}
HANDOVER = 25.0
HALF_LIFE_H = 6.0

app = FastAPI(title="ZeroBounce-108 API", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if OUT.exists():
    app.mount("/maps", StaticFiles(directory=str(OUT)), name="maps")

# Load zerobounce.py artifacts once on startup
PTS = pd.read_csv(DATA / "corridor_points_2km.csv")
HOS = pd.read_csv(DATA / "hospitals_nh16.csv")
MAT = json.loads((DATA / "matrix.json").read_text(encoding="utf-8"))
P2H = np.array(MAT["p2h"], dtype=float)
BACK = np.array(MAT["back"], dtype=float)
TRAUMA_IDX = [i for i, t in enumerate(HOS["tier"]) if t in ("L1", "L2")]

# In-memory live state: ER 1-tap heartbeats & MIST pre-arrival queue
HEARTBEATS: dict[int, dict] = {}
MIST_PACKETS: list[dict] = []


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(h))


def age_now(hb: dict) -> float:
    """Age of a status report: age when entered + time since it was entered."""
    since = datetime.now(timezone.utc) - datetime.fromisoformat(hb["updated_at"])
    return hb["age_hours"] + since.total_seconds() / 3600


def effective_capability(h_idx: int, severity: str, shift_i: int) -> tuple[float, float, str]:
    """Returns (p_capable, confidence_c, status_note)."""
    tier = HOS.loc[h_idx, "tier"]
    prior = PRIOR[severity][tier][shift_i]
    hb = HEARTBEATS.get(h_idx)
    if not hb:
        return prior, 0.0, "No live heartbeat (using tier prior)"
    age = age_now(hb)
    c = 0.5 ** (age / HALF_LIFE_H)
    p_cap = c * hb["reported_capable"] + (1.0 - c) * prior
    note = f"Heartbeat {'OPEN' if hb['reported_capable'] else 'DOWN'} ({age:.1f}h ago, c={c:.2f})"
    return p_cap, c, note


class RouteRequest(BaseModel):
    lat: float = Field(..., example=20.7030, description="Crash latitude on/near NH-16")
    lon: float = Field(..., example=86.1130, description="Crash longitude on/near NH-16")
    severity: Literal["mild", "moderate", "severe"] = "severe"
    shift: Literal["day", "night"] = "night"


class HeartbeatRequest(BaseModel):
    hospital_idx: int = Field(..., ge=0, description="Row index from GET /api/hospitals")
    reported_capable: Literal[0, 1] = Field(..., description="1 = trauma ready, 0 = CT/surgeon unavailable")
    age_hours: float = Field(0.0, ge=0.0, le=72.0, description="Simulated hours since confirmation")


class MistPacketRequest(BaseModel):
    hospital_idx: int = Field(..., ge=0)
    eta_min: float
    severity: Literal["mild", "moderate", "severe"]
    time_of_injury_iso: str | None = None  # None means not recorded
    mechanism: str = Field(..., example="High-speed two-wheeler collision, no helmet")
    injuries: str = Field(..., example="Head laceration, suspected femur fracture")
    signs: str = Field(..., example="AVPU: Voice only; heavy active bleeding")
    treatment_given: str = Field(..., example="Firm pressure bandage applied; kept flat")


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
    # Snap crash location to nearest sampled NH-16 corridor point for cached OSRM drive times
    dists = haversine_km(req.lat, req.lon, PTS["lat"].values, PTS["lon"].values)
    pt_idx = int(np.argmin(dists))
    snap_km = float(PTS.loc[pt_idx, "km_marker"])
    shift_i = 0 if req.shift == "day" else 1

    evaluated = []
    for h_idx, r in HOS.iterrows():
        tier = r["tier"]
        t_drive = float(P2H[pt_idx, h_idx])
        t_door = float(DOOR[tier][shift_i])
        t_second = HANDOVER + float(BACK[h_idx]) + float(DOOR["L1"][shift_i])
        p_cap, conf_c, note = effective_capability(h_idx, req.severity, shift_i)
        p_bounce = 1.0 - p_cap
        expected_min = t_drive + t_door + p_bounce * t_second

        evaluated.append(
            {
                "hospital_idx": int(h_idx),
                "name": r["name"],
                "tier": tier,
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "drive_min": round(t_drive, 1),
                "door_min": round(t_door, 1),
                "bounce_prob": round(p_bounce, 3),
                "confidence_c": round(conf_c, 2),
                "expected_definitive_min": round(expected_min, 1),
                "call_ahead_flag": bool(conf_c < 0.5 and tier not in ("L1",)),
                "status_note": note,
            }
        )

    nearest = min(evaluated, key=lambda x: x["drive_min"])
    nearest_trauma = min([x for x in evaluated if x["hospital_idx"] in TRAUMA_IDX], key=lambda x: x["drive_min"])
    ranked = sorted(evaluated, key=lambda x: x["expected_definitive_min"])
    best = ranked[0]

    return {
        "snapped_corridor_km": snap_km,
        "snap_offset_km": round(float(dists[pt_idx]), 2),
        "severity": req.severity,
        "shift": req.shift,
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


@app.post("/api/mist")
def send_mist_packet(req: MistPacketRequest):
    if req.hospital_idx >= len(HOS):
        raise HTTPException(404, "Invalid hospital_idx")
    prep = []
    if req.severity == "severe":
        prep = ["Clear CT / Trauma Bay", "Alert Surgery & Anaesthesia On-Call", "Check Blood Storage / Cross-Match"]
    elif req.severity == "moderate":
        prep = ["Prepare Trauma Bed & Ortho Review", "Ready X-Ray / FAST Ultrasound"]
    else:
        prep = ["Standard Casualty Bay Assessment"]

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