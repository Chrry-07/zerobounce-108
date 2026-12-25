# ZeroBounce-108: Capability-Aware Trauma Routing & Golden-Hour Gap Mapper (NH-16 Odisha)

## 1. Theme and Problem
* **Theme:** Theme 3 — Emergency Care that Saves Crash Victims
* **Problem:** India's road crash severity climbed from **21.6 deaths per 100 accidents (2005)** to **36.3 deaths per 100 accidents (2024)**. Distance to the *nearest hospital building* is the wrong metric for severe highway trauma: transporting a critically injured crash victim to a clinic, PHC, or rural CHC that lacks a working CT scanner, surgical team, or blood storage at that hour causes a **secondary inter-facility transfer ("hospital bouncing")** that consumes the Golden Hour.
* **Evidence:** A 2024 prehospital trauma study at **AIIMS Bhubaneswar** (Odisha's own NH-16 Level-1 trauma center, PMC11006027) found that **83%** of arriving trauma patients were referred from other facilities with a median injury-to-hospital time of **250 minutes**. Indian tertiary trauma studies (Verma et al.) further document pre-transfer notification in under **1%** of referred cases, while Odisha Assembly data reports **74%** of sanctioned specialist doctor posts vacant across rural CHCs.

## 2. Solution Overview
**ZeroBounce-108** is a software-only trauma routing engine, Golden-Hour Gap Mapper, and MIST pre-arrival handover prototype built on **164.5 km of Odisha's NH-16 corridor (Khordha → Bhubaneswar → Cuttack → Chandikhole → Bhadrak)** across **56 mapped health facilities**.

* **Who Uses It:**
  * **108 EMRI ambulance crews & dispatchers:** Receive a capability-aware destination recommendation, bounce-risk breakdown, and facility warnings, then send a structured MIST handover packet ahead of arrival.
  * **Hospital ER trauma desks:** View incoming MIST packets with auto-generated prep checklists and send 1-tap readiness heartbeats (`OPEN` / `DOWN`).
  * **State Health & District Road Safety Committees:** Use the Golden-Hour Gap Map and What-If Upgrade simulator to identify which single district hospital upgrade eliminates the most highway gap kilometers.
* **Human-in-the-Loop Rule:** ZeroBounce-108 recommends destinations and shows its reasoning and confidence score; **the EMT always makes the final transport decision**.

## 3. How It Works
1. **Deterministic Clinical Triage (`triage.py`):** Evaluates field vitals (`GCS`, `SBP`, `RR`, `SpO2`, unequal pupils, major injury) to classify patients into `head`, `unstable`, `major`, or `minor` categories, maps them to router severity levels (`severe`, `moderate`, `mild`), and attaches real facility warnings (e.g., relocated trauma ICU status or partial verification).
2. **Decay-Aware Capability Router (`zerobounce.py` & `api.py`):** Instead of routing to the closest building, ZeroBounce minimizes expected **time to definitive trauma care**:

   ```text
   destination = argmin over hospitals h of:
       T_drive(x, h)
     + T_door(h, shift)
     + (1 - P_capable(h)) * (T_handover + T_retransfer(h -> L1) + T_door(L1, shift))
   ```

   * **Live Confidence Decay:** Hospital status heartbeats age continuously in real time and decay exponentially with a **6-hour half-life** (`c = 0.5 ** (age_hours / 6)`), blending live reports back toward tier priors: `P_capable = c * reported + (1 - c) * prior`.
   * **Safety Cap & Corridor Geofence:** A `"ready"` heartbeat can never upgrade a non-L1/L2 facility (`PHC`, `CHC`, `H`, `DH`) above its structural prior, preventing small clinics from winning severe trauma cases. Coordinates more than **5.0 km** outside the NH-16 corridor are rejected with HTTP `400`.
3. **Golden-Hour Gap Map & What-If Planner (`outputs/gap_map.html`):** Sweeps 83 points spaced every 2 km along NH-16 using real OSRM driving times to map >60-minute gaps (Day vs. Night), overlay all 56 facilities, simulate upgrading **District Headquarters Hospital, Jajpur**, and support live click-to-route queries against FastAPI.
4. **MIST Pre-Arrival Handover (`POST /api/mist`, `GET /api/mist`):** Sends Mechanism, Injuries, Signs, Treatment, route-derived ETA, nullable injury timestamp (`null` if unrecorded so send time is never mistaken for injury time), and a severity-matched ER prep checklist.

### Repository Layout
* `zerobounce.py` — NH-16 corridor sweep, OSRM matrix builder/cache, What-If upgrade ranker, Monte Carlo stress test, and interactive Gap Map generator.
* `api.py` — Offline-ready FastAPI backend (`/api/route`, `/api/triage-route`, `/api/heartbeat`, `/api/mist`, `/api/hospitals`, `/api/proofs`, `/maps/gap_map.html`).
* `triage.py` & `test_triage.py` — Clinical triage classifier, facility warning notes, and automated unit tests.
* `data/` — Cleaned 56-facility table (`hospitals_nh16.csv`), verified hub audit (`hubs.csv`), 2 km corridor coordinates (`corridor_points_2km.csv`), and cached OSRM travel-time matrix (`matrix.json`).
* `outputs/` — Generated benchmark tables (`summary.csv`, `what_if_upgrades.csv`, `stress_test.csv`) and standalone interactive map (`gap_map.html`).

## 4. Setup and Run
Core routing calculations, unit tests, simulation sweeps, and the FastAPI backend run 100% offline from committed datasets and data/matrix.json (Python 3.11+ required). Viewing outputs/gap_map.html requires internet access to load Leaflet.js and OpenStreetMap background tiles.

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Run clinical triage unit tests (4 tests)
python test_triage.py

# 3. Run NH-16 corridor sweep, upgrade analysis, stress test, and regenerate outputs/gap_map.html
python zerobounce.py

# 4. Start the FastAPI backend and interactive map server
uvicorn api:app --reload
```

Once running, open:
* **Interactive NH-16 Gap Map & Click-to-Route Demo:** `http://127.0.0.1:8000/maps/gap_map.html`
* **Interactive API Docs (Swagger UI for Triage-Route, Heartbeat, MIST):** `http://127.0.0.1:8000/docs`

*(Tip: Call `DELETE http://127.0.0.1:8000/api/heartbeat` to clear simulated hospital status reports between test runs.)*

## 5. Data and Components
All data sources and libraries are free and open-source (**₹0 software BOM**):
* **Road Network & Driving Times:** **OpenStreetMap** road geometry and **OSRM** (`router.project-osrm.org`) driving-duration matrix, cached locally in `data/corridor_points_2km.csv` (83 points) and `data/matrix.json`.
* **Health Facilities Dataset:** **HDX / Humanitarian OpenStreetMap Team (HOTOSM)** India Health Facilities GeoJSON dataset (Oct 2026), filtered to NH-16 and manually cleaned to **56 facilities** in `data/hospitals_nh16.csv` (`2 L1`, `2 L2`, `1 DH`, `5 CHC`, `23 PHC`, `23 H`).
* **Core Trauma Hub Audit:** `data/hubs.csv` records verification status (`yes`/`partial`) and public evidence URLs for the four L1/L2 hubs (AIIMS Bhubaneswar, SCB Medical College Cuttack, Capital Hospital Bhubaneswar, Ashwini Trauma Centre Cuttack).
* **Software Stack:** Python 3.11, NumPy, Pandas, Requests, FastAPI, Uvicorn, Pydantic, and Leaflet.js (`requirements.txt`).

## 6. Results, Modelled Estimates & Where It Fails
> **Honesty & Simulation Notice:** All timing numbers below are **simulation estimates** combining real OSRM road travel times with **team-chosen capability priors** — not measured facility readiness rates or clinical field-trial results. Triage thresholds in `triage.py` are unvalidated prototype rules.

### Automated Verification
* `python test_triage.py`: **4/4 unit tests passing**.
* API safety guards verified: out-of-corridor coordinates (e.g., Delhi, 1249.1 km from NH-16) rejected with HTTP `400`; live heartbeat aging (`age_now`), non-L1/L2 `"ready"` safety cap, `"partial"` hub downgrade to `DH` on non-mild trauma, and `call_ahead_flag` (`confidence < 0.5`) verified.

### Proof 1: NH-16 Corridor Sweep (83 points × 56 facilities, `outputs/summary.csv`)
| Shift & Severity | Nearest Building Median (Gap >60m) | Nearest Trauma L1/L2 Median (Gap >60m) | ZeroBounce-108 Median (Gap >60m) |
| :--- | :---: | :---: | :---: |
| Day — Severe | 90.1 min (138 km) | 43.0 min (50 km) | **43.0 min (50 km)** |
| Day — Moderate | 72.6 min (106 km) | 42.3 min (50 km) | **42.3 min (46 km)** |
| Night — Severe | 112.4 min (162 km) | 53.1 min (58 km) | **50.6 min (58 km)** |
| Night — Moderate | 102.9 min (162 km) | 49.9 min (58 km) | **49.9 min (58 km)** |

### Proof 2: Top Actionable Infrastructure Upgrade (`outputs/what_if_upgrades.csv`)
* Upgrading **District Headquarters Hospital, Jajpur (`DH`)** to 24×7 trauma readiness (modelled at 92% night capability) removes **50 km** of the 58 km night severe Golden-Hour gap (**9.85 min** average corridor time saved).
* *(While upgrading `PHC Panokoili` mathematically removes 58 km, upgrading an existing District Headquarters Hospital is the realistic public-health target.)*

### Proof 3: Stress Test & Break-Even Failure Point (Night Severe, 300 Monte Carlo runs, `outputs/stress_test.csv`)
| Report Error | Report Age | True Status Half-Life | Nearest Mean | Nearest Trauma Mean | ZeroBounce Mean | % Worse Than Nearest Trauma |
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
1. **Fresh corrupted reports beat ZeroBounce:** When live hospital self-reports have **≥20% error** and are **1–6 hours old**, high confidence `c` causes ZeroBounce to underperform static `nearest_trauma` routing (**18.2%–46.7% worse**). Once reports age to 24 hours, exponential decay blends back toward **team-chosen priors** and recovers performance to **1.2%–1.3% worse**.
2. **Backup L1 transfer assumption:** Precomputed secondary transfer time (`back`) assumes the nearest *other* L1 hub is available even if that backup L1 has also reported `DOWN`.
3. **Coarse `"DOWN"` status flag:** Marking a facility `DOWN` (e.g., CT scanner unavailable) penalizes mild trauma cases as well, even when mild injuries do not require CT imaging.
4. **Upgrade simulation prior:** The What-If upgrade ranking models an upgraded district trauma unit at **92%** night readiness, higher than ordinary L2 night priors (65%).
5. **Partial hub verification & benchmark split:** `Capital Hospital Bhubaneswar` remains marked `partial` (stabilisation only; no confirmed neurosurgery/neuro ICU). In live routing (`api.py`), partially verified facilities are downgraded to `DH` capability for non-mild trauma and excluded for `head`/`major` triage; the static corridor benchmark (`zerobounce.py`) still models Capital Hospital at baseline `L2` prior. Real rural deployments also require SMS fallback when mobile data drops.
6. **Free-flow travel times & duplicated config:** OSRM durations do not capture monsoon flooding, dense fog, night visibility slowdowns, or highway traffic jams. Model constants are currently mirrored between `zerobounce.py` and `api.py` and should be unified into a single config module before pilot deployment.

## 7. Demo and Pitch Links
* **Demo Video (≤2 min):** `[PASTE PUBLIC GOOGLE DRIVE LINK HERE]`
* **Pitch Deck (≤10 slides):** `[PASTE PUBLIC GOOGLE DRIVE LINK HERE]`

## 8. Team
* **Charitha Bhanavath (Member A):** NH-16 corridor extraction & OSRM matrix pipeline (`zerobounce.py`), decay-aware routing & Monte Carlo stress-test simulation, FastAPI backend (`api.py`), interactive Gap Map with What-If upgrade & click-to-route demo, README & PoC packaging.
* **Rashmika Parthagunta (Member B):** NH-16 hospital dataset cleaning & hub evidence verification (`data/hospitals_nh16.csv`, `data/hubs.csv`), clinical triage engine & unit tests (`triage.py`, `test_triage.py`), Card 01 Idea Submission & Pitch Deck lead.
