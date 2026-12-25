"""ZeroBounce-108 Integrated FastAPI Backend (Member A + Member B triage.py).
Core routing, simulation proofs, and MIST packets run 100% offline from data/.
Start: uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi.responses import RedirectResponse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from triage import NOTES as HUB_NOTES
from triage import Patient, classify

DATA = Path("data")
OUT = Path("outputs")

PRIOR = {
    "severe":   {"L1": (0.97, 0.95), "L2": (0.80, 0.65), "DH": (0.50, 0.30), "H": (0.30, 0.20), "CHC": (0.10, 0.05), "PHC": (0.02, 0.01)},
    "moderate": {"L1": (0.98, 0.96), "L2": (0.92, 0.84), "DH": (0.75, 0.55), "H": (0.60, 0.45), "CHC": (0.40, 0.22), "PHC": (0.15, 0.05)},
    "mild":     {"L1": (0.99, 0.98), "L2": (0.98, 0.95), "DH": (0.95, 0.88), "H": (0.90, 0.80), "CHC": (0.85, 0.68), "PHC": (0.75, 0.45)},
}
DOOR = {"L1": (12, 18), "L2": (16, 24), "DH": (22, 35), "H": (22, 35), "CHC": (28, 42), "PHC": (30, 45)}
HANDOVER = 25.0
HALF_LIFE_H = 6.0
STABILISE_IF_OVER_MIN = 30
BASIC_TIERS = ("DH", "CHC", "H")
NOT_GENERAL = ("child", "kids", "women", "maternity", "eye", "cancer", "dispensary", "phc")

TRIAGE_TO_SEVERITY = {
    "head": "severe",
    "unstable": "severe",
    "major": "moderate",
    "minor": "mild",
}

app = FastAPI(title="ZeroBounce-108 API", version="2.2")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/maps/index.html")
def redirect_maps_dispatch():
    return RedirectResponse(url="/index.html")


@app.get("/maps/er.html")
def redirect_maps_er():
    return RedirectResponse(url="/er.html")


if OUT.exists():
    app.mount("/maps", StaticFiles(directory=str(OUT)), name="maps")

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
L1_IDX = [i for i, t in enumerate(HOS["tier"]) if t == "L1"]


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(h))


# Nearest NH-16 corridor point for each hospital (used for live cascading L1 fallback)
HOS_CORRIDOR_PT = [
    int(np.argmin(haversine_km(float(r["lat"]), float(r["lon"]), PTS["lat"].values, PTS["lon"].values)))
    for _, r in HOS.iterrows()
]

HEARTBEATS: dict[int, dict] = {}
MIST_PACKETS: list[dict] = []


def age_now(hb: dict) -> float:
    since = datetime.now(timezone.utc) - datetime.fromisoformat(hb["updated_at"])
    return hb["age_hours"] + since.total_seconds() / 3600.0


def is_l1_degraded(h_idx: int) -> bool:
    hb = HEARTBEATS.get(h_idx)
    return bool(hb and hb["reported_capable"] == 0)


def backup_transfer_min(h_idx: int, target_l1: int | None = None) -> tuple[float, bool]:
    """Dynamic backup L1 transfer time accounting for live L1 outages."""
    open_l1 = [i for i in L1_IDX if i != h_idx and not is_l1_degraded(i)]
    if target_l1 is not None:
        if all(not is_l1_degraded(i) for i in L1_IDX if i != h_idx):
            return float(BACK[h_idx]), False
        return float(P2H[HOS_CORRIDOR_PT[h_idx], target_l1]), False
    # All other L1s healthy -> exact precomputed OSRM BACK time
    if len(open_l1) == len([i for i in L1_IDX if i != h_idx]):
        return float(BACK[h_idx]), False
    # At least one other L1 open -> route backup penalty via open L1
    if open_l1:
        return min(float(P2H[HOS_CORRIDOR_PT[h_idx], i]) for i in open_l1), False
    # Dual L1 outage -> escalate penalty and signal corridor alert
    return max(float(BACK[h_idx]), 45.0), True


def corridor_alert_status() -> str | None:
    if L1_IDX and all(is_l1_degraded(i) for i in L1_IDX):
        return "DUAL_L1_DEGRADED: Both verified L1 hubs reported unavailable. Escalate to 108 State Command and stabilise at nearest open hub."
    return None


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
    if str(HOS.loc[h_idx, "verified"]).strip().lower() == "partial" and severity != "mild":
        tier = "DH"
    prior = PRIOR[severity][tier][shift_i]
    hb = HEARTBEATS.get(h_idx)
    if not hb:
        return prior, 0.0, "No live heartbeat (using tier prior)"
    age = age_now(hb)
    outage = hb.get("outage_type", "closed")

    # Severity-aware degradation: CT/ICU outage does not block mild trauma
    if hb["reported_capable"] == 0 and severity == "mild" and outage in ("ct_down", "icu_full"):
        label = "CT scanner down" if outage == "ct_down" else "ICU full"
        return prior, 0.0, f"{label} ({age:.1f}h ago) — mild trauma unaffected"

    c = 0.5 ** (age / HALF_LIFE_H)
    p_cap = c * hb["reported_capable"] + (1.0 - c) * prior
    if tier not in ("L1", "L2"):
        p_cap = min(p_cap, prior)  # "ready" heartbeat cannot upgrade a non-trauma facility

    if hb["reported_capable"]:
        status = "OPEN"
    else:
        status = {"ct_down": "CT DOWN", "icu_full": "ICU FULL"}.get(outage, "CLOSED")
    note = f"Heartbeat {status} ({age:.1f}h ago, c={c:.2f})"
    return p_cap, c, note


def build_decision_trace(best: dict, nearest: dict, plan: dict | None = None) -> dict:
    extra_drive = round(best["drive_min"] - nearest["drive_min"], 1)
    near_bounce_pct = round(nearest["bounce_prob"] * 100)
    near_penalty = round(max(0.0, nearest["expected_definitive_min"] - nearest["drive_min"] - nearest["door_min"]), 1)
    saved = round(nearest["expected_definitive_min"] - best["expected_definitive_min"], 1)

    if plan and plan.get("mode") == "stabilise_transfer":
        stop = plan["stop"]
        summary = (
            f"Unstable patient >{STABILISE_IF_OVER_MIN} min from L1/L2: stabilise first at "
            f"{stop['name']} ({stop['drive_min']} min), then transfer ~{plan['leg2_min']} min to {best['name']}."
        )
    elif plan and plan.get("mode") == "bed_protection":
        summary = (
            f"Minor trauma routed locally to {best['name']} ({best['tier']}, {best['drive_min']} min) "
            f"to protect L1/L2 trauma bays for critical crashes."
        )
    elif best["hospital_idx"] == nearest["hospital_idx"]:
        summary = f"Routing directly to {best['name']} ({best['tier']}); nearest facility is optimal for this severity."
    else:
        summary = (
            f"Bypassed {nearest['name']} ({nearest['tier']}, {abs(extra_drive):.1f} min closer): "
            f"{near_bounce_pct}% bounce risk adds ~{near_penalty:.0f} min expected re-transfer delay "
            f"(net {saved:.0f} min faster to definitive care)."
        )
    return {
        "bypassed_hospital": nearest["name"],
        "bypassed_tier": nearest["tier"],
        "extra_drive_min": extra_drive,
        "bypassed_bounce_pct": near_bounce_pct,
        "bypassed_expected_transfer_penalty_min": near_penalty,
        "net_minutes_saved": saved,
        "summary": summary,
    }


def basic_options(severity: str) -> list[dict]:
    """Non-trauma hospitals usable for stabilisation or minor care, respecting severity-aware outages."""
    rows = []
    for i, r in HOS.iterrows():
        if r["tier"] not in BASIC_TIERS or any(w in r["name"].lower() for w in NOT_GENERAL):
            continue
        hb = HEARTBEATS.get(i)
        if hb and hb["reported_capable"] == 0:
            if not (severity == "mild" and hb.get("outage_type") in ("ct_down", "icu_full")):
                continue
        rows.append(
            {
                "hospital_idx": int(i),
                "name": r["name"],
                "tier": r["tier"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "verified": str(r["verified"]),
            }
        )
    return rows


def add_routing_mode(req, category: str, result: dict, shift_i: int) -> None:
    pt = int(np.argmin(haversine_km(req.lat, req.lon, PTS["lat"].values, PTS["lon"].values)))
    sev = result["severity"]
    opts = [{**o, "drive_min": round(float(P2H[pt, o["hospital_idx"]]), 1)} for o in basic_options(sev)]
    unstable = (
        (req.sbp is not None and req.sbp < 90)
        or (req.spo2 is not None and req.spo2 < 90)
        or (req.rr is not None and not 10 <= req.rr <= 29)
    )
    hubs = [
        i for i in TRAUMA_IDX
        if str(HOS.loc[i, "verified"]).strip().lower() == "yes"
        and HEARTBEATS.get(i, {}).get("reported_capable", 1) == 1
    ]
    hub_min = min((float(P2H[pt, i]) for i in hubs), default=1e9)

    if unstable and hub_min > STABILISE_IF_OVER_MIN:
        near = sorted((o for o in opts if o["drive_min"] <= hub_min - 15), key=lambda o: o["drive_min"])
        l1 = [i for i in hubs if HOS.loc[i, "tier"] == "L1"]
        # Fall back to any open verified hub (or any L1 if dual-L1 degraded) so two-stage never vanishes silently
        dest_candidates = l1 or hubs or L1_IDX
        if near and dest_candidates:
            stop = next((o for o in near if o["tier"] == "DH" and o["drive_min"] <= near[0]["drive_min"] + 10), near[0])
            dest = min(
                dest_candidates,
                key=lambda i: float(P2H[HOS_CORRIDOR_PT[stop["hospital_idx"]], i]),
            )
            leg2_raw, _ = backup_transfer_min(stop["hospital_idx"], target_l1=int(dest))
            leg2 = round(leg2_raw, 1)
            full = compute_route(req.lat, req.lon, "severe", req.shift, None, only=int(dest))
            result["recommendation"] = full["recommendation"]
            result["plan"] = {
                "mode": "stabilise_transfer",
                "stop": stop,
                "leg2_min": leg2,
                "total_min": round(stop["drive_min"] + HANDOVER + leg2, 1),
            }
    elif category == "minor":
        near = [o for o in opts if o["drive_min"] <= 45]
        if near:
            pick = min(near, key=lambda o: o["drive_min"] + (1 - PRIOR["mild"][o["tier"]][shift_i]) * 60)
            full = compute_route(req.lat, req.lon, "mild", req.shift, None, only=pick["hospital_idx"])
            result["recommendation"] = full["recommendation"]
            result["plan"] = {"mode": "bed_protection"}

    if "plan" in result:
        rec = result["recommendation"]
        if str(rec["verified"]).strip().lower() != "yes" and result["plan"]["mode"] == "bed_protection":
            rec["facility_warnings"].append("Unverified facility: call before going.")
        for k, base in (
            ("minutes_saved_vs_nearest", "nearest_hospital"),
            ("minutes_saved_vs_nearest_trauma", "nearest_trauma_l1_l2"),
        ):
            result[k] = round(result["baselines"][base]["expected_definitive_min"] - rec["expected_definitive_min"], 1)
        result["decision_trace"] = build_decision_trace(rec, result["baselines"]["nearest_hospital"], result["plan"])


def compute_route(
    lat: float,
    lon: float,
    severity: str,
    shift: str,
    allowed: set | None = None,
    only: int | None = None,
) -> dict:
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
        back_min, _ = backup_transfer_min(int(h_idx))
        t_second = HANDOVER + back_min + float(DOOR["L1"][shift_i])
        p_cap, conf_c, note = effective_capability(int(h_idx), severity, shift_i)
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
    if only is not None:
        pool = [evaluated[only]]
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
        "decision_trace": build_decision_trace(best, nearest),
        "corridor_alert": corridor_alert_status(),
        "top_3_options": ranked[:3],
        "emt_advisory": "EMT makes final transport decision. Call ahead if confidence < 0.50.",
    }


class RouteRequest(BaseModel):
    lat: float = Field(..., json_schema_extra={"example": 20.7030})
    lon: float = Field(..., json_schema_extra={"example": 86.1130})
    severity: Literal["mild", "moderate", "severe"] = "severe"
    shift: Literal["day", "night"] = "night"


class TriageRouteRequest(BaseModel):
    lat: float = Field(..., json_schema_extra={"example": 20.7030})
    lon: float = Field(..., json_schema_extra={"example": 86.1130})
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
    outage_type: Literal["closed", "ct_down", "icu_full"] = "closed"


class MistPacketRequest(BaseModel):
    hospital_idx: int = Field(..., ge=0)
    eta_min: float
    severity: Literal["mild", "moderate", "severe"]
    time_of_injury_iso: str | None = None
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
        "outage_type": req.outage_type,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    c = round(0.5 ** (req.age_hours / HALF_LIFE_H), 3)
    return {
        "hospital": HOS.loc[req.hospital_idx, "name"],
        "tier": HOS.loc[req.hospital_idx, "tier"],
        "reported_capable": req.reported_capable,
        "outage_type": req.outage_type,
        "age_hours": req.age_hours,
        "confidence_c": c,
        "corridor_alert": corridor_alert_status(),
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
    allowed = {"head": {"yes"}, "major": {"yes"}, "unstable": {"yes", "partial"}}.get(triage_category)
    result = compute_route(req.lat, req.lon, severity, req.shift, allowed)
    result["triage_category"] = triage_category
    add_routing_mode(req, triage_category, result, 0 if req.shift == "day" else 1)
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
    packet_id = f"MIST-{len(MIST_PACKETS)+1:03d}"
    prep_codes = ",".join(
        "CT" if "CT" in p else "SURG" if "Surgery" in p else "BLD" if "Blood" in p
        else "ORTHO" if "Ortho" in p else "XRAY" if "X-Ray" in p else "CAS"
        for p in prep
    )
    sms_fallback = (
        f"ZB108|{packet_id}|{req.severity.upper()}|ETA:{req.eta_min:.0f}m|"
        f"M:{req.mechanism[:20]}|I:{req.injuries[:20]}|S:{req.signs[:36]}|PREP:{prep_codes}"
    )[:158]

    packet = {
        "packet_id": packet_id,
        "received_at_utc": datetime.now(timezone.utc).isoformat(),
        "destination_hospital": HOS.loc[req.hospital_idx, "name"],
        "destination_tier": HOS.loc[req.hospital_idx, "tier"],
        "er_prep_checklist": prep,
        "sms_fallback": sms_fallback,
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

UI = Path("ui")
if UI.exists():
    app.mount("/ui", StaticFiles(directory=str(UI), html=True), name="ui_prefix")
    app.mount("/", StaticFiles(directory=str(UI), html=True), name="ui")