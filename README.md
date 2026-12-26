# ZeroBounce-108: Capability-Aware Trauma Routing & Golden-Hour Gap Mapper (NH-16 Odisha)

> **When the first hospital counts, know what it can treat.**

## 1. Theme and Problem
* **Theme:** Theme 3 — Emergency Care that Saves Crash Victims
* **Problem:** India's road crash severity climbed from **21.6 deaths per 100 accidents (2005)** to **36.3 deaths per 100 accidents (2024)** (MoRTH data, as reported). Distance to the *nearest hospital building* is the wrong metric for severe highway trauma: taking a critically injured victim to a clinic, PHC, or rural CHC lacking a working CT scanner, surgical team, or blood storage at that hour causes a **secondary inter-facility transfer ("hospital bouncing")** that consumes the Golden Hour.
* **Policy Trigger (Dec 2026):** As reported in December 2026, Odisha's 108 ambulances may now take crash victims to empanelled private hospitals too — choosing the *nearest suitable facility* — and may not transfer a stabilised patient onward from an empanelled hospital to a higher one. That makes the **first destination choice** critical.
* **Evidence:** A 2024 prehospital trauma study at **AIIMS Bhubaneswar** (`PMC11006027`, cohort studied **Feb–Apr 2022**, `n = 102`) found that **83%** of arriving trauma patients were referred from other facilities with a median injury-to-arrival time of **250 minutes**. Indian tertiary trauma studies (Verma et al.) further document pre-transfer notification in under **1%** of referred cases, while Odisha Assembly data reports **74%** of sanctioned specialist doctor posts vacant across rural CHCs.

## 2. Solution Overview
**ZeroBounce-108** is a software-only trauma routing engine, Golden-Hour Gap Mapper, live ER handover/readiness console, and shadow-mode audit backend built on **164.5 km of Odisha's NH-16 corridor (Khordha → Bhubaneswar → Cuttack → Chandikhole → Bhadrak)** across **56 mapped health facilities** (sampled at 83 points, `km 0.0–164.0` every 2 km).

* **Who Uses It:**
  * **108 EMRI ambulance crews & dispatchers (`/index.html`):** Get a capability-aware recommendation, bounce-risk trace, and live outage rerouting, then log an **Accept & Send MIST** or **Override (with reason)** decision. All vitals safely start at **`Not taken`** (routed as possible head injury until assessed) and detailed vitals expand on tap.
  * **Hospital ER trauma desks (`/er.html`):** Filter incoming MIST alerts by their own **hospital inbox**, track a huge live **arrival countdown**, read full 2-line wrapped **Signs**, view a **lossless 2G SMS fallback**, and send **1-tap readiness heartbeats** (`Open` / `CT Down` / `ICU Full` / `Closed`).
  * **State Health & District Road Safety Committees (`/maps/gap_map.html`):** Inspect >60-minute Golden-Hour gaps (Day vs. Night), click anywhere on NH-16 for live comparison, and test which district hospital upgrade closes the most gap kilometers.
* **Human-in-the-Loop Rule:** ZeroBounce-108 recommends destinations and explains its reasoning and confidence; **the EMT always makes the final transport decision** within approved protocol.

## 3. How It Works
1. **Deterministic Clinical Triage (`triage.py`):** Evaluates field vitals (`GCS`, `SBP`, `RR`, `SpO2`, unequal pupils, major injury) to classify patients into `head`, `unstable`, `major`, or `minor`, maps them to severity (`severe`, `moderate`, `mild`), and attaches real facility notes (e.g., relocated SCB trauma ICU after the March 2026 fire).
2. **Decay-Aware Capability Router (`config.py`, `zerobounce.py`, `api.py`):** Minimizes expected **time to definitive trauma care**:

   ```text
   destination = argmin over hospitals h of:
       T_drive(x, h)
     + T_door(h, shift)
     + (1 - P_capable(h)) * (T_handover + T_retransfer(h -> L1) + T_door(L1, shift))
   ```

   * **Shared Config (`config.py`):** Single source of truth for priors, door times, handover penalty (25 min), half-life (6 h), geofence (5 km), and upgrade sensitivity sweep.
   * **Live Confidence Decay:** Hospital heartbeats age continuously (`c = 0.5 ** (age_hours / 6)`), blending back toward tier priors: `P_capable = c * reported + (1 - c) * prior`.
   * **Safety Guards:** `"ready"` heartbeats can never upgrade non-L1/L2 facilities above their structural prior. Severity-aware `CT Down` / `ICU Full` flags do not block mild trauma. Minor trauma avoids bouncing next-door L1/L2 patients to unverified private `H` facilities. Coordinates >5.0 km off NH-16 return HTTP `400`.
3. **Persistence, Per-Hospital Inbox & Shadow-Mode Audit (`api.py`):**
   * **SQLite (`data/zerobounce.db`, auto-created):** Heartbeats, MIST packets, and EMT accept/override decisions survive server restarts.
   * **Per-Hospital ER Inbox:** `GET /api/mist?hospital_idx=<id>` isolates alerts per hospital; Stop 1 stabilisation packets are tagged `is_stabilise_stop: true` and sent *before* the L1 packet.
   * **Optional Auth (`ZB_ADMIN_TOKEN`):** Open in local demo mode; set `ZB_ADMIN_TOKEN` (`.env.example`) to protect heartbeat writes and reset endpoints with `X-ZB-Token`.
   * **Shadow-Mode Audit:** `POST /api/decision`, `GET /api/audit/decisions`, and `GET /api/audit/decisions.csv` track acceptance, override rate, reasons, and pre-alert count for District Health review.
4. **Lossless 2G SMS Fallback (`build_sms_fallback`):** Encodes severity, ETA, **all 4 vitals**, abbreviated M/I/T codes, and ER prep codes strictly within 160 ASCII chars — e.g.:
   `ZB108|MIST-001|SEV|E14m|G8 B80 R34 O85|M:2W-TRK|I:HD,CHST|T:O2,CLR|P:CT,SURG,BLD`
5. **Golden-Hour Gap Map & Sensitivity Analysis (`outputs/gap_map.html`):** Sweeps all 83 NH-16 corridor points with cached OSRM travel times, keeping 2-decimal precision so map counts match `outputs/summary.csv`, `outputs/what_if_upgrades.csv`, and `outputs/upgrade_sensitivity.csv` identically.

### Repository Layout
* `config.py` — Unified model constants and runtime paths (single source of truth).
* `zerobounce.py` — NH-16 corridor sweep, OSRM matrix cache, What-If & sensitivity exporter, Monte Carlo stress test, and Gap Map generator.
* `api.py` — Offline-ready FastAPI backend with SQLite persistence, lossless SMS encoder, audit log/CSV export, and static UI hosting on port 8000.
* `triage.py` — Clinical triage classifier and verified hub operational notes.
* `ui/index.html`, `ui/er.html`, `ui/style.css`, `ui/corridor_points_2km.csv` — Dispatch Console, ER Trauma Desk Console (inbox filter + 1-tap heartbeats + live countdown), and shared styles.
* `test_triage.py`, `test_api.py` — Automated unit tests (4 triage test methods covering 25 scenarios + 9 backend/persistence/SMS/auth/safety tests).
* `data/` — 56-facility table (`hospitals_nh16.csv`), verified hub audit (`hubs.csv`), 2 km corridor coordinates (`corridor_points_2km.csv`), cached OSRM matrix (`matrix.json`).
* `outputs/` — Generated benchmark tables (`summary.csv`, `what_if_upgrades.csv`, `upgrade_sensitivity.csv`, `stress_test.csv`) and standalone interactive map (`gap_map.html`).
* `Dockerfile`, `.env.example`, `requirements.txt` — Reproducible container and pinned Python environment.

## 4. Setup and Run
Core routing, SQLite persistence, triage, simulations, unit tests, and MIST packets run **100% offline** from `data/` (Python 3.11+ or 3.12). Background map tiles and Google Fonts require internet access.

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Run automated tests (13 test methods: triage + backend/safety/persistence/SMS/auth/audit)
python test_triage.py -v
python test_api.py -v

# 3. Regenerate NH-16 corridor outputs, sensitivity table, stress test, and Gap Map
python zerobounce.py

# 4. Start the unified FastAPI + UI server
uvicorn api:app --reload
```

Or run with Docker:
```bash
docker build -t zerobounce-108 .
docker run --rm -p 8000:8000 zerobounce-108
```

Once running, open:
* **Dispatch Console (EMT screen):** `http://127.0.0.1:8000/index.html`
* **ER Incoming & Readiness Desk:** `http://127.0.0.1:8000/er.html`
* **Interactive NH-16 Gap Map & Click-to-Route:** `http://127.0.0.1:8000/maps/gap_map.html`
* **Swagger API Docs:** `http://127.0.0.1:8000/docs`
* **Shadow-Mode Audit CSV:** `http://127.0.0.1:8000/api/audit/decisions.csv`

*(Optional: copy `.env.example` to `.env` and set `ZB_ADMIN_TOKEN` to protect `POST/DELETE /api/heartbeat` and `DELETE /api/mist` with header `X-ZB-Token`.)*

## 5. Data, Components and Pilot Cost
* **Road Network & Driving Times:** OpenStreetMap + OSRM (`router.project-osrm.org`), cached locally in `data/corridor_points_2km.csv` (83 points) and `data/matrix.json`.
* **Health Facilities:** HDX / HOTOSM India Health Facilities GeoJSON dataset (Oct 2026), cleaned to **56 facilities** (`2 L1`, `2 L2`, `1 DH`, `5 CHC`, `23 PHC`, `23 H`). Core 4 hubs are audited in `data/hubs.csv` (`3 yes`, `1 partial`).
* **Software Stack (₹0 license cost):** Python 3.11/3.12, SQLite (stdlib), NumPy, Pandas, Requests, FastAPI, Uvicorn, Pydantic, Leaflet.js.

### Staged 6-Month District Pilot & Cost Estimate (Assumed Prices)
* **Deployer:** District Health Authority with the 108 ambulance operator.
| Stage | Activities | Safety Gate |
| :--- | :--- | :--- |
| **Month 1** | Confirm hospital capabilities (including private empanelled sites) & agree bypass protocol | Protocol approved |
| **Months 2–3** | Shadow mode alongside existing dispatch without changing transport decisions (`decisions.csv` audit) | Doctors review disagreements |
| **Months 4–6** | Live trial with 10 ambulances + participating ER desks | Safety approval to expand |

* **Estimated 6-month pilot cost: ~₹4.06 lakh** (`tablets ₹1.50 lakh` · `facility verification ₹1.20 lakh` · `setup & crew training ₹1.00 lakh` · `hosting & data ₹0.36 lakh`; recurring scaling is driven mainly by per-corridor verification audits and ambulance tablets, not software licenses).
* **Pilot KPIs:** time to definitive treatment, onward referral rate, pre-arrival MIST rate (vs `<1%` baseline), and EMT override rate.

## 6. Results, Sensitivity, Modelled Estimates & Where It Fails
> **Honesty & Simulation Notice:** All timing numbers below are **simulation estimates** combining real OSRM driving times with **team-chosen capability priors** — not clinical field-trial results. Triage thresholds in `triage.py` are unvalidated prototype rules.

### Automated Verification
* `python test_triage.py -v`: **4/4 test methods passing** (25 scenario subtests + 3 safety invariants).
* `python test_api.py -v`: **9/9 test methods passing** (geofence `400`, safe all-null head-injury default, SQLite persistence across reload, non-L1/L2 safety cap, optional `X-ZB-Token` auth `401`, dual-L1 degradation & severity-aware CT-down, minor-case unverified-`H` guard, lossless ≤160-char 2G SMS, per-hospital inbox isolation, decision audit + CSV export, and proofs sensitivity table).

### Proof 1: NH-16 Corridor Sweep (83 points × 56 facilities, `outputs/summary.csv`)
| Shift & Severity | Nearest Building Median (Gap >60m) | Nearest Trauma L1/L2 Median (Gap >60m) | ZeroBounce-108 Median (Gap >60m) |
| :--- | :---: | :---: | :---: |
| Day — Severe | 90.1 min (138 km) | 43.0 min (50 km) | **43.0 min (50 km)** |
| Day — Moderate | 72.6 min (106 km) | 42.3 min (50 km) | **42.3 min (46 km)** |
| Night — Severe | 112.4 min (162 km) | 53.1 min (58 km) | **50.6 min (58 km)** |
| Night — Moderate | 102.9 min (162 km) | 49.9 min (58 km) | **49.9 min (58 km)** |

*Key insight:* Most of the static gain comes from bypassing non-trauma facilities (`112.4 → 53.1 min`). ZeroBounce adds **2.5 min** at the static night-severe median, and its decisive advantage over static `nearest_trauma` appears during **live L1/L2 degradation (`CT Down` / `ICU Full` / `Closed`)**.

### Proof 2: Infrastructure Upgrade & Sensitivity (`outputs/what_if_upgrades.csv`, `outputs/upgrade_sensitivity.csv`)
| Assumed Night Readiness at DHH Jajpur (`DH`) | Remaining Gap >60 min | Gap Removed (from 58 km) | Avg Time Saved |
| :---: | :---: | :---: | :---: |
| `65%` *(baseline L2 night prior)* | 58 km | **0 km** | 1.55 min |
| `80%` *(strengthened L2)* | 50 km | **8 km** | 5.69 min |
| **`92%`** *(dedicated 24×7 trauma unit)* | **8 km** | **50 km** | **9.85 min** |

*(While upgrading `PHC, Panokoili` mathematically removes 58 km, upgrading **DHH Jajpur** is the realistic public-health target — and only closes the >60 min gap when staffed reliably near L1 night readiness, not baseline 65% L2.)*

### Proof 3: Stress Test & Break-Even Failure Point (Night Severe, 300 runs, `outputs/stress_test.csv`)
| Report Error | Report Age | True Half-Life | Nearest Mean | Nearest Trauma Mean | ZeroBounce Mean | % Worse Than Nearest Trauma |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | 1 h | 24 h | 108.6 min | 58.7 min | **42.9 min** | **0.6%** |
| 0% | 1 h | 3 h | 109.1 min | 58.3 min | **48.3 min** | 5.7% |
| 10% | 1 h | 3 h | 108.6 min | 59.2 min | 58.0 min | 19.3% |
| **20%** | **6 h** | **24 h** | 108.4 min | **58.3 min** | **59.0 min** | **18.2% (Failure)** |
| **20%** | **1 h** | **3 h** | 108.2 min | **59.1 min** | **66.3 min** | **31.6% (Failure)** |
| 20% | 24 h | 24 h | 108.6 min | 57.5 min | **55.9 min** | **1.3% (Decay recovery)** |
| **40%** | **1 h** | **3 h** | 108.6 min | **59.8 min** | **80.1 min** | **46.7% (Failure)** |
| 40% | 24 h | 24 h | 108.7 min | 58.1 min | **56.3 min** | **1.2% (Decay recovery)** |

### Where It Fails & Known Limitations
1. **Fresh corrupted reports beat ZeroBounce:** At **≥20% report error** and **1–6 h age**, ZeroBounce underperforms static `nearest_trauma` by **18.2%–46.7%**. Exponential decay recovers toward priors by 24 h (`1.2%–1.3%`).
2. **Unverified non-hub facilities:** `52/56` mapped facilities (92.9%) remain `verified="no"`, including 4 PHCs with coordinate-only labels. `UGPHC, Tangi` is conservatively kept as tier `H` (83 min est. at km 70); if downgraded to `PHC`, its modelled penalty worsens to 104 min.
3. **Corridor span arithmetic:** The road route spans `164.5 km` (`km_marker` `0.0–164.0`); gap totals multiply 83 sampled 2-km buckets (`83 × 2 = 166 km` upper bound).
4. **Partial hub benchmark split:** `Capital Hospital Bhubaneswar` is `partial` (stabilisation only). Live routing (`api.py`) downgrades it to `DH` for non-mild cases and excludes it for `head`/`major`; static benchmarks (`zerobounce.py`) still use baseline `L2`.
5. **No live traffic, weather, or bundled map tiles:** OSRM durations ignore monsoon flooding, fog, and congestion. Leaflet tiles/fonts require internet unless bundled locally for rural tablets.
6. **SMS gateway transport not wired yet:** `/api/mist` produces GSM-safe ≤160-char SMS payloads ready for a 2G gateway, but no live telecom SIM/SMS provider is attached in this PoC.

## 7. Demo and Pitch Links
* **Demo Video (≤2 min):** `https://drive.google.com/file/d/185bFLfyYYX4idJJZHrlpc3nAD24Ys7Gw/view?usp=drive_link`
* **Pitch Deck (≤10 slides):** `https://drive.google.com/file/d/15PRP3uyFC-I-9S2v-BgVsyPhzxFJ5Rqt/view?usp=drive_link`

## 8. Team
* **Charitha Bhanavath (Member A):** NH-16 corridor extraction & OSRM matrix pipeline (`zerobounce.py`, `config.py`), decay-aware routing & Monte Carlo stress/sensitivity simulations, FastAPI + SQLite backend, lossless 2G SMS encoder & audit log (`api.py`, `test_api.py`), Gap Map & PoC packaging.
* **Rashmika Parthagunta (Member B):** NH-16 hospital dataset cleaning & hub evidence verification (`data/hospitals_nh16.csv`, `data/hubs.csv`), clinical triage engine & unit tests (`triage.py`, `test_triage.py`), Dispatch/ER UI polish (`ui/`), Card 01 Idea Submission & Pitch Deck lead.
