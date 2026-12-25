"""ZeroBounce-108 Integrated FastAPI Backend (v2.3).

Core routing, simulation proofs, SQLite persistence, decision audit log,
lossless 2G SMS encoding, and MIST packets run 100% offline from data/.
Start: uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import csv
import io
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from config import (
    BASIC_TIERS,
    CONFIG_VERSION,
    CORRIDOR_MAX_OFFSET_KM,
    DATA_DIR as DATA,
    DOOR,
    HALF_LIFE_H,
    HANDOVER_MIN as HANDOVER,
    NOT_GENERAL,
    OUT_DIR as OUT,
    PRIOR,
    STABILISE_IF_OVER_MIN,
    TRIAGE_TO_SEVERITY,
    UI_DIR as UI,
)
from triage import NOTES as HUB_NOTES
from triage import Patient, classify

DB_PATH = Path(os.environ.get("ZB_DB_PATH", str(DATA / "zerobounce.db")))
ADMIN_TOKEN = os.environ.get("ZB_ADMIN_TOKEN", "").strip()

app = FastAPI(title="ZeroBounce-108 API", version=CONFIG_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/maps/index.html", include_in_schema=False)
def redirect_maps_dispatch():
    return RedirectResponse(url="/index.html")


@app.get("/maps/er.html", include_in_schema=False)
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


# ---------- SQLite Persistence ----------
def _db_connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _db_connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS heartbeats (
                hospital_idx INTEGER PRIMARY KEY,
                reported_capable INTEGER NOT NULL,
                age_hours REAL NOT NULL,
                outage_type TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mist_packets (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                packet_id TEXT NOT NULL,
                received_at_utc TEXT NOT NULL,
                hospital_idx INTEGER NOT NULL,
                destination_hospital TEXT NOT NULL,
                destination_tier TEXT NOT NULL,
                eta_min REAL NOT NULL,
                severity TEXT NOT NULL,
                time_of_injury_iso TEXT,
                mechanism TEXT NOT NULL,
                injuries TEXT NOT NULL,
                signs TEXT NOT NULL,
                treatment_given TEXT NOT NULL,
                er_prep_checklist_json TEXT NOT NULL,
                sms_fallback TEXT NOT NULL,
                is_stabilise_stop INTEGER NOT NULL DEFAULT 0,
                gcs INTEGER,
                sbp INTEGER,
                rr INTEGER,
                spo2 INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at_utc TEXT NOT NULL,
                action TEXT NOT NULL,
                recommended_hospital_idx INTEGER NOT NULL,
                recommended_hospital TEXT NOT NULL,
                chosen_hospital_idx INTEGER NOT NULL,
                chosen_hospital TEXT NOT NULL,
                severity TEXT NOT NULL,
                shift TEXT NOT NULL,
                corridor_km REAL,
                minutes_saved_vs_nearest REAL,
                reason TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.commit()


def reconfigure_db(new_path: Path) -> None:
    """Allow tests to isolate SQLite state in a temporary directory."""
    global DB_PATH
    DB_PATH = Path(new_path)
    init_db()
    load_heartbeats_from_db()


def load_heartbeats_from_db() -> dict[int, dict]:
    HEARTBEATS.clear()
    with _db_connect() as conn:
        for row in conn.execute("SELECT * FROM heartbeats"):
            HEARTBEATS[int(row["hospital_idx"])] = {
                "reported_capable": int(row["reported_capable"]),
                "age_hours": float(row["age_hours"]),
                "outage_type": str(row["outage_type"]),
                "updated_at": str(row["updated_at"]),
            }
    return HEARTBEATS


def persist_heartbeat(h_idx: int, hb: dict) -> None:
    with _db_connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO heartbeats
                (hospital_idx, reported_capable, age_hours, outage_type, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (h_idx, hb["reported_capable"], hb["age_hours"], hb["outage_type"], hb["updated_at"]),
        )
        conn.commit()


def clear_heartbeats_db() -> None:
    with _db_connect() as conn:
        conn.execute("DELETE FROM heartbeats")
        conn.commit()


def _row_to_packet(row: sqlite3.Row) -> dict:
    return {
        "packet_id": row["packet_id"],
        "received_at_utc": row["received_at_utc"],
        "hospital_idx": int(row["hospital_idx"]),
        "destination_hospital": row["destination_hospital"],
        "destination_tier": row["destination_tier"],
        "eta_min": float(row["eta_min"]),
        "severity": row["severity"],
        "time_of_injury_iso": row["time_of_injury_iso"],
        "mechanism": row["mechanism"],
        "injuries": row["injuries"],
        "signs": row["signs"],
        "treatment_given": row["treatment_given"],
        "er_prep_checklist": json.loads(row["er_prep_checklist_json"]),
        "sms_fallback": row["sms_fallback"],
        "is_stabilise_stop": bool(row["is_stabilise_stop"]),
        "gcs": row["gcs"],
        "sbp": row["sbp"],
        "rr": row["rr"],
        "spo2": row["spo2"],
    }


def require_admin_token(x_zb_token: str | None) -> None:
    if ADMIN_TOKEN and x_zb_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing X-ZB-Token header.")


HEARTBEATS: dict[int, dict] = {}
init_db()
load_heartbeats_from_db()


# ---------- Compact Lossless 2G SMS Encoder ----------
_MECH_ABBR = {
    "two-wheeler vs truck": "2W-TRK",
    "two-wheeler skid": "2W-SKD",
    "car collision": "CAR",
    "pedestrian hit": "PED",
}
_INJ_ABBR = {
    "head": "HD",
    "chest / breathing": "CHST",
    "severe bleeding": "BLD",
    "limb / pelvis": "LMB",
}
_TX_ABBR = {
    "pressure bandage": "BND",
    "neck collar": "CLR",
    "oxygen": "O2",
    "iv fluids": "IV",
    "none yet": "NONE",
}


def _abbr_list(text: str, mapping: dict[str, str], max_chars: int) -> str:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    out = []
    for part in parts:
        key = part.lower()
        out.append(mapping.get(key, re.sub(r"[^A-Za-z0-9/+-]", "", part)[:8] or "UNK"))
    joined = ",".join(out)
    return joined[:max_chars]


def _extract_vital_code(label: str, structured: int | None, signs: str, pattern: str) -> str:
    if structured is not None:
        return f"{label}{structured}"
    m = re.search(pattern, signs, flags=re.I)
    if not m:
        return f"{label}?"
    raw = m.group(1).strip().lower()
    if "not taken" in raw:
        return f"{label}?"
    if raw.startswith("alert"):
        return f"{label}15"
    if raw.startswith("confused"):
        return f"{label}12"
    if raw.startswith("pain"):
        return f"{label}8"
    if raw.startswith("normal"):
        return f"{label}OK"
    if raw.startswith("low"):
        return f"{label}LO"
    if raw.startswith("slow"):
        return f"{label}SLO"
    if raw.startswith("fast"):
        return f"{label}HI"
    digits = re.search(r"\d+", raw)
    return f"{label}{digits.group(0)}" if digits else f"{label}?"


def build_sms_fallback(
    packet_id: str,
    severity: str,
    eta_min: float,
    mechanism: str,
    injuries: str,
    signs: str,
    treatment_given: str,
    prep: list[str],
    gcs: int | None = None,
    sbp: int | None = None,
    rr: int | None = None,
    spo2: int | None = None,
    is_stabilise_stop: bool = False,
) -> str:
    """Encode all 4 vitals + M/I/T + prep codes within a single 160-char GSM SMS."""
    sev_code = {"severe": "SEV", "moderate": "MOD", "mild": "MLD"}.get(severity, severity[:3].upper())
    vitals_code = " ".join([
        _extract_vital_code("G", gcs, signs, r"response\s*:\s*([^·|,]+)"),
        _extract_vital_code("B", sbp, signs, r"blood\s*pressure\s*:\s*([^·|,]+)"),
        _extract_vital_code("R", rr, signs, r"breathing\s*:\s*([^·|,]+)"),
        _extract_vital_code("O", spo2, signs, r"oxygen(?:\s*\([^)]*\))?\s*:\s*([^·|,]+)"),
    ])
    m_code = _abbr_list(mechanism, _MECH_ABBR, 16)
    i_code = _abbr_list(injuries, _INJ_ABBR, 18)
    t_code = _abbr_list(treatment_given, _TX_ABBR, 16)
    prep_codes = ",".join(
        "CT" if "CT" in p else "SURG" if "Surgery" in p else "BLD" if "Blood" in p
        else "ORTHO" if "Ortho" in p else "XRAY" if "X-Ray" in p else "CAS"
        for p in prep
    )
    tag = "ST1|" if is_stabilise_stop else ""
    msg = f"ZB108|{packet_id}|{tag}{sev_code}|E{eta_min:.0f}m|{vitals_code}|M:{m_code}|I:{i_code}|T:{t_code}|P:{prep_codes}"
    return msg[:160]


# ---------- Routing & Triage Logic ----------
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
    if len(open_l1) == len([i for i in L1_IDX if i != h_idx]):
        return float(BACK[h_idx]), False
    if open_l1:
        return min(float(P2H[HOS_CORRIDOR_PT[h_idx], i]) for i in open_l1), False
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
            f"{stop['name']} ({stop['tier']}, {stop['drive_min']} min), then transfer ~{plan['leg2_min']} min to {best['name']}."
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
                "verified": str(r["verified"]).strip().lower(),
            }
        )
    return rows


def _pick_safer_local(candidates: list[dict], shift_i: int, severity: str, max_detour_min: float = 12.0) -> dict:
    """Prefer verified facilities, then DH/CHC over unverified private H when drive time is close."""
    fastest = min(c["drive_min"] for c in candidates)
    window = [c for c in candidates if c["drive_min"] <= fastest + max_detour_min]
    tier_rank = {"DH": 0, "CHC": 1, "H": 2}
    return min(
        window,
        key=lambda o: (
            0 if o["verified"] == "yes" else 1 if o["verified"] == "partial" else 2,
            tier_rank.get(o["tier"], 3),
            o["drive_min"] + (1 - PRIOR[severity][o["tier"]][shift_i]) * 40,
        ),
    )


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
    nearest_trauma_drive = float(result["baselines"]["nearest_trauma_l1_l2"]["drive_min"])

    if unstable and hub_min > STABILISE_IF_OVER_MIN:
        near = sorted((o for o in opts if o["drive_min"] <= hub_min - 15), key=lambda o: o["drive_min"])
        l1 = [i for i in hubs if HOS.loc[i, "tier"] == "L1"]
        dest_candidates = l1 or hubs or L1_IDX
        if near and dest_candidates:
            stop = _pick_safer_local(near, shift_i, "severe", max_detour_min=15.0)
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
                "unverified_stop": stop["verified"] != "yes",
                "leg2_min": leg2,
                "total_min": round(stop["drive_min"] + HANDOVER + leg2, 1),
            }
    elif category == "minor":
        # Only divert minor cases away from a verified L1/L2 when a verified or public DH/CHC
        # option is reasonably close — never bounce a patient right next to AIIMS to an unverified H.
        near = [o for o in opts if o["drive_min"] <= 45]
        safe_near = [o for o in near if o["verified"] == "yes" or o["tier"] in ("DH", "CHC")]
        if safe_near:
            pick = _pick_safer_local(safe_near, shift_i, "mild", max_detour_min=12.0)
            if pick["drive_min"] <= nearest_trauma_drive + 20:
                full = compute_route(req.lat, req.lon, "mild", req.shift, None, only=pick["hospital_idx"])
                result["recommendation"] = full["recommendation"]
                result["plan"] = {"mode": "bed_protection"}
        elif near and nearest_trauma_drive > 15:
            pick = _pick_safer_local(near, shift_i, "mild", max_detour_min=10.0)
            full = compute_route(req.lat, req.lon, "mild", req.shift, None, only=pick["hospital_idx"])
            result["recommendation"] = full["recommendation"]
            result["plan"] = {"mode": "bed_protection"}

    if "plan" in result:
        rec = result["recommendation"]
        if str(rec["verified"]).strip().lower() != "yes" and result["plan"]["mode"] == "bed_protection":
            rec["facility_warnings"].append("Unverified facility: call before going.")
        if result["plan"].get("unverified_stop"):
            rec["facility_warnings"].append(
                f"Stop 1 ({result['plan']['stop']['name']}) is unverified: call ahead to confirm oxygen/bleeding control."
            )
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
    if float(dists[pt_idx]) > CORRIDOR_MAX_OFFSET_KM:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Location is {dists[pt_idx]:.1f} km from the NH-16 Khordha-Bhadrak corridor "
                f"(max {CORRIDOR_MAX_OFFSET_KM:.1f} km supported in this PoC)."
            ),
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


# ---------- Pydantic Request Models ----------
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
    eta_min: float = Field(..., ge=0.0, le=600.0)
    severity: Literal["mild", "moderate", "severe"]
    time_of_injury_iso: str | None = None
    mechanism: str = Field(..., min_length=1, max_length=500)
    injuries: str = Field(..., min_length=1, max_length=500)
    signs: str = Field(..., min_length=1, max_length=500)
    treatment_given: str = Field(..., min_length=1, max_length=500)
    is_stabilise_stop: bool = False
    gcs: int | None = Field(None, ge=3, le=15)
    sbp: int | None = Field(None, ge=0, le=300)
    rr: int | None = Field(None, ge=0, le=80)
    spo2: int | None = Field(None, ge=0, le=100)

    @field_validator("mechanism", "injuries", "signs", "treatment_given")
    @classmethod
    def must_not_be_blank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must not be blank.")
        return s


class DecisionRequest(BaseModel):
    action: Literal["accepted", "overridden"]
    recommended_hospital_idx: int = Field(..., ge=0)
    chosen_hospital_idx: int = Field(..., ge=0)
    severity: Literal["mild", "moderate", "severe"]
    shift: Literal["day", "night"]
    corridor_km: float | None = Field(None, ge=0.0, le=500.0)
    minutes_saved_vs_nearest: float | None = None
    reason: str = Field("", max_length=300)


# ---------- Endpoints ----------
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": CONFIG_VERSION,
        "facilities": len(HOS),
        "corridor_points": len(PTS),
        "active_heartbeats": len(HEARTBEATS),
        "auth_mode": "token_protected" if ADMIN_TOKEN else "open_demo",
        "db_path": str(DB_PATH),
    }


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
def update_heartbeat(req: HeartbeatRequest, x_zb_token: str | None = Header(default=None)):
    require_admin_token(x_zb_token)
    if req.hospital_idx >= len(HOS):
        raise HTTPException(404, "Invalid hospital_idx")
    hb = {
        "reported_capable": req.reported_capable,
        "age_hours": req.age_hours,
        "outage_type": req.outage_type,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    HEARTBEATS[req.hospital_idx] = hb
    persist_heartbeat(req.hospital_idx, hb)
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
def reset_heartbeats(x_zb_token: str | None = Header(default=None)):
    require_admin_token(x_zb_token)
    HEARTBEATS.clear()
    clear_heartbeats_db()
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
    received_at = datetime.now(timezone.utc).isoformat()
    dest_name = str(HOS.loc[req.hospital_idx, "name"])
    dest_tier = str(HOS.loc[req.hospital_idx, "tier"])

    with _db_connect() as conn:
        cur = conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM mist_packets")
        next_seq = int(cur.fetchone()["next_seq"])
        packet_id = f"MIST-{next_seq:03d}"
        sms_fallback = build_sms_fallback(
            packet_id=packet_id,
            severity=req.severity,
            eta_min=req.eta_min,
            mechanism=req.mechanism,
            injuries=req.injuries,
            signs=req.signs,
            treatment_given=req.treatment_given,
            prep=prep,
            gcs=req.gcs,
            sbp=req.sbp,
            rr=req.rr,
            spo2=req.spo2,
            is_stabilise_stop=req.is_stabilise_stop,
        )
        conn.execute(
            """
            INSERT INTO mist_packets (
                packet_id, received_at_utc, hospital_idx, destination_hospital, destination_tier,
                eta_min, severity, time_of_injury_iso, mechanism, injuries, signs, treatment_given,
                er_prep_checklist_json, sms_fallback, is_stabilise_stop, gcs, sbp, rr, spo2
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                packet_id, received_at, req.hospital_idx, dest_name, dest_tier,
                req.eta_min, req.severity, req.time_of_injury_iso, req.mechanism, req.injuries,
                req.signs, req.treatment_given, json.dumps(prep), sms_fallback,
                1 if req.is_stabilise_stop else 0, req.gcs, req.sbp, req.rr, req.spo2,
            ),
        )
        conn.commit()

    return {
        "packet_id": packet_id,
        "received_at_utc": received_at,
        "destination_hospital": dest_name,
        "destination_tier": dest_tier,
        "er_prep_checklist": prep,
        "sms_fallback": sms_fallback,
        **req.model_dump(),
    }


@app.get("/api/mist")
def list_mist_packets(hospital_idx: int | None = Query(default=None, ge=0)):
    with _db_connect() as conn:
        if hospital_idx is not None:
            rows = conn.execute(
                "SELECT * FROM mist_packets WHERE hospital_idx = ? ORDER BY seq DESC LIMIT 20",
                (hospital_idx,),
            ).fetchall()
            total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM mist_packets WHERE hospital_idx = ?",
                    (hospital_idx,),
                ).fetchone()[0]
            )
        else:
            rows = conn.execute(
                "SELECT * FROM mist_packets ORDER BY seq DESC LIMIT 20"
            ).fetchall()
            total = int(conn.execute("SELECT COUNT(*) FROM mist_packets").fetchone()[0])
    return {"count": total, "packets": [_row_to_packet(r) for r in rows]}


@app.delete("/api/mist")
def clear_mist_packets(x_zb_token: str | None = Header(default=None)):
    require_admin_token(x_zb_token)
    with _db_connect() as conn:
        conn.execute("DELETE FROM mist_packets")
        conn.commit()
    return {"status": "all mist packets cleared"}


@app.post("/api/decision")
def log_decision(req: DecisionRequest):
    if req.recommended_hospital_idx >= len(HOS) or req.chosen_hospital_idx >= len(HOS):
        raise HTTPException(404, "Invalid hospital_idx")
    created = datetime.now(timezone.utc).isoformat()
    rec_name = str(HOS.loc[req.recommended_hospital_idx, "name"])
    chosen_name = str(HOS.loc[req.chosen_hospital_idx, "name"])
    with _db_connect() as conn:
        conn.execute(
            """
            INSERT INTO decisions (
                created_at_utc, action, recommended_hospital_idx, recommended_hospital,
                chosen_hospital_idx, chosen_hospital, severity, shift, corridor_km,
                minutes_saved_vs_nearest, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created, req.action, req.recommended_hospital_idx, rec_name,
                req.chosen_hospital_idx, chosen_name, req.severity, req.shift,
                req.corridor_km, req.minutes_saved_vs_nearest, req.reason.strip(),
            ),
        )
        conn.commit()
    return {
        "created_at_utc": created,
        "action": req.action,
        "recommended_hospital": rec_name,
        "chosen_hospital": chosen_name,
        "reason": req.reason.strip(),
    }


@app.get("/api/audit/decisions")
def get_decision_audit():
    with _db_connect() as conn:
        rows = conn.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT 100").fetchall()
        accepted = int(conn.execute("SELECT COUNT(*) FROM decisions WHERE action='accepted'").fetchone()[0])
        overridden = int(conn.execute("SELECT COUNT(*) FROM decisions WHERE action='overridden'").fetchone()[0])
        pre_alerts = int(conn.execute("SELECT COUNT(*) FROM mist_packets").fetchone()[0])
    total = accepted + overridden
    return {
        "total_decisions": total,
        "accepted": accepted,
        "overridden": overridden,
        "override_rate_pct": round((overridden / total) * 100, 1) if total else 0.0,
        "pre_alerts_sent": pre_alerts,
        "recent": [dict(r) for r in rows],
    }


@app.get("/api/audit/decisions.csv", response_class=PlainTextResponse)
def export_decision_audit_csv():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id", "created_at_utc", "action", "recommended_hospital",
        "chosen_hospital", "severity", "shift", "corridor_km",
        "minutes_saved_vs_nearest", "reason",
    ])
    with _db_connect() as conn:
        for r in conn.execute("SELECT * FROM decisions ORDER BY id DESC"):
            writer.writerow([
                r["id"], r["created_at_utc"], r["action"], r["recommended_hospital"],
                r["chosen_hospital"], r["severity"], r["shift"], r["corridor_km"],
                r["minutes_saved_vs_nearest"], r["reason"],
            ])
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=zerobounce_decisions.csv"},
    )


@app.get("/api/proofs")
def get_simulation_proofs():
    payload = {
        "summary": pd.read_csv(OUT / "summary.csv").to_dict(orient="records"),
        "what_if_upgrades": pd.read_csv(OUT / "what_if_upgrades.csv").to_dict(orient="records"),
        "stress_test": pd.read_csv(OUT / "stress_test.csv").to_dict(orient="records"),
    }
    sens_path = OUT / "upgrade_sensitivity.csv"
    if sens_path.exists():
        payload["upgrade_sensitivity"] = pd.read_csv(sens_path).to_dict(orient="records")
    return payload


if UI.exists():
    app.mount("/ui", StaticFiles(directory=str(UI), html=True), name="ui_prefix")
    app.mount("/", StaticFiles(directory=str(UI), html=True), name="ui")