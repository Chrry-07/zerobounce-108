"""ZeroBounce-108: capability-aware trauma routing SIMULATION, NH-16 Odisha.
Run: python zerobounce.py   (first run needs internet; later runs use data/ cache)"""
import csv, hashlib, html, json, math, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd, requests

from config import (
    DATA_DIR as DATA,
    DEFAULT_UPGRADE_NIGHT_PROB,
    DOOR,
    GAP_MIN,
    HALF_LIFE_H as HALF_LIFE,
    HANDOVER_MIN as HANDOVER,
    OUT_DIR as OUT,
    PRIOR,
    UPGRADE_NIGHT_PROBS,
)

UA = {"User-Agent": "ZeroBounce108-hackathon/2.3"}
OSRM = "https://router.project-osrm.org"
HDX = ("https://production-raw-data-api.s3.amazonaws.com/ISO3/IND/health_facilities/"
       "hotosm_ind_health_facilities_osm_geojson.zip")
TOWNS = [(20.1820,85.6220),(20.2961,85.8245),(20.4625,85.8830),(20.7030,86.1130),(21.0574,86.5010)]

# Benchmark sweeps severe and moderate trauma (mild is used in live API bed-protection mode).
P = {k: PRIOR[k] for k in ("severe", "moderate")}


def km(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    h = np.sin((c-a)/2)**2 + np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 12742*np.arcsin(np.sqrt(h))

def get(url, **kw):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=120, **kw); r.raise_for_status(); return r
        except requests.RequestException as e:
            print("  retrying:", e); time.sleep(5*(attempt+1))
    raise SystemExit("Download failed. Check your internet and run again.")

def corridor():
    f = DATA/"corridor_points_2km.csv"
    if f.exists(): return pd.read_csv(f)
    s = ";".join(f"{lon},{lat}" for lat, lon in TOWNS)
    c = get(f"{OSRM}/route/v1/driving/{s}?overview=full&geometries=geojson").json()["routes"][0]["geometry"]["coordinates"]
    lon, lat = np.array(c).T
    d = np.r_[0, np.cumsum(km(lat[:-1], lon[:-1], lat[1:], lon[1:]))]
    marks = np.arange(0, d[-1], 2.0)
    df = pd.DataFrame({"km_marker": marks, "lat": np.interp(marks, d, lat), "lon": np.interp(marks, d, lon)})
    df.to_csv(f, index=False); return df

def hubs():
    """Editable file. Set verified=yes only after YOU check the source, and paste its URL."""
    f = DATA/"hubs.csv"
    if not f.exists():
        rows = [("AIIMS Bhubaneswar",20.2300,85.7779,"L1"), ("SCB Medical College Cuttack",20.4734,85.8910,"L1"),
                ("Capital Hospital Bhubaneswar",20.2608,85.8221,"L2"), ("Ashwini Trauma Centre Cuttack",20.4900,85.8300,"L2")]
        with f.open("w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["name","lat","lon","tier","verified","evidence_url"])
            w.writerows([(*r, "no", "") for r in rows])
    return pd.read_csv(f)

def tier_of(name):
    n = name.lower()
    words = set(n.replace("."," ").replace(","," ").replace("("," ").replace(")"," ").split())
    if words & {"phc"} or "primary health" in n: return "PHC"
    if words & {"chc"} or "community health" in n: return "CHC"
    if words & {"dhh","sdh"} or any(k in n for k in ("district head", "district hospital", "sub-divisional", "sub divisional")): return "DH"
    return "H"   # capability unknown; never auto-promoted to a trauma tier

def facilities(pts):
    f = DATA / "hospitals_nh16.csv"
    if f.exists():
        df = pd.read_csv(f)
        print(f"Using existing {f} ({len(df)} facilities)")
        return df

    z = DATA / "hotosm_ind_health_facilities_osm_geojson.zip"
    if not z.exists(): z.write_bytes(get(HDX).content)
    rows = hubs().to_dict("records")
    skip = ("dental","eye","netra","veterinary","animal","ayur","homeo","fertility","ivf","skin","diagnostic",
            "patholog","pharma","medical store","optic","physio","maternity","clinic")
    with zipfile.ZipFile(z) as zf:
        feats = [x for n in zf.namelist() if n.endswith(".geojson") for x in json.loads(zf.read(n))["features"]]
    for x in feats:
        p, g = x.get("properties") or {}, x.get("geometry") or {}
        name = (p.get("name") or "").strip()
        if not name or not g.get("coordinates") or any(s in name.lower() for s in skip): continue
        if p.get("amenity") != "hospital" and p.get("healthcare") not in ("hospital","centre"): continue
        xy = np.array(g["coordinates"], dtype=object)
        while g["type"] != "Point" and isinstance(xy[0][0], (list, np.ndarray)): xy = xy[0]
        lon, lat = (xy if g["type"] == "Point" else np.array(list(xy), float).mean(axis=0))
        lat, lon = float(lat), float(lon)
        if km(lat, lon, pts.lat.values, pts.lon.values).min() > 12: continue
        if any(km(lat, lon, r["lat"], r["lon"]) < .45 for r in rows): continue
        rows.append(dict(name=name, lat=lat, lon=lon, tier=tier_of(name), verified="no", evidence_url=""))
    df = pd.DataFrame(rows)
    # keep hubs + government facilities + whatever is nearest to each road point, then fill to 60
    near = {int(np.argmin(km(a, b, df.lat.values, df.lon.values))) for a, b in zip(pts.lat, pts.lon)}
    df["rank"] = [0 if t in ("L1","L2") else 1 if i in near else 2 if t != "H" else 3 for i, t in enumerate(df.tier)]
    df = df.sort_values("rank", kind="stable").head(60).drop(columns="rank").reset_index(drop=True)
    df.to_csv(f, index=False); return df

def table(src, dst):
    xy = src + dst
    s = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in xy)
    q = (f"?sources={';'.join(map(str, range(len(src))))}"
         f"&destinations={';'.join(map(str, range(len(src), len(xy))))}&annotations=duration")
    time.sleep(1.2)
    d = get(f"{OSRM}/table/v1/driving/{s}{q}").json()["durations"]
    return [[(v/60 if v is not None else 1e6) for v in row] for row in d]

def matrices(pts, hos):
    p = list(zip(pts.lat, pts.lon)); h = list(zip(hos.lat, hos.lon))
    l1 = [i for i, t in enumerate(hos.tier) if t == "L1"]
    if not l1: raise SystemExit("data/hubs.csv needs at least one L1 hospital.")
    key = hashlib.md5(json.dumps([p, h, l1]).encode()).hexdigest()
    f = DATA/"matrix.json"
    if f.exists() and (c := json.loads(f.read_text()))["key"] == key: return np.array(c["p2h"]), np.array(c["back"])
    p2h = []
    for i in range(0, len(p), 20):
        print(f"  driving times {i}/{len(p)}"); p2h += table(p[i:i+20], h)
    t = table(h, [h[i] for i in l1])
    back = [min([v for k, v in enumerate(row) if l1[k] != j] or [0]) for j, row in enumerate(t)]
    f.write_text(json.dumps(dict(key=key, p2h=p2h, back=back)))
    return np.array(p2h), np.array(back)

def stress(p2h, choice, second, door, prior, s, rng, runs=300):
    """Truth differs from what the router assumes, and reports go out of date."""
    rows, n = [], len(prior); pts = np.arange(len(p2h))
    for error in (0, .1, .2, .4):
        for age in (1, 6, 24):
            for true_hl in (3, 24):   # how fast real status changes; router does not know
                res = {k: [] for k in ("nearest", "nearest_trauma", "zerobounce")}
                for _ in range(runs):
                    true_p = np.clip(prior + rng.uniform(-.25, .25, n), 0, 1)
                    old = rng.random(n) < true_p
                    now = np.where(rng.random(n) < 1-.5**(age/true_hl), rng.random(n) < true_p, old)
                    report = old ^ (rng.random(n) < error)
                    c = .5**(age/HALF_LIFE)
                    belief = c*report + (1-c)*prior
                    pick = dict(choice, zerobounce=(p2h + door + (1-belief)*second).argmin(1))
                    for k, j in pick.items():
                        res[k].append(p2h[pts, j] + door[j] + ~now[j]*second[j])
                a = {k: np.concatenate(v) for k, v in res.items()}
                row = dict(report_error=error, report_age_h=age, true_half_life_h=true_hl)
                for k, v in a.items(): row[f"{k}_mean"] = round(v.mean(), 1)
                for base in ("nearest", "nearest_trauma"):
                    row[f"pct_worse_than_{base}"] = round(100*(a["zerobounce"] > a[base]+2).mean(), 1)
                rows.append(row)
    return pd.DataFrame(rows)

def main():
    DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    pts = corridor(); hos = facilities(pts); p2h, back = matrices(pts, hos)
    tiers = list(hos.tier); n = len(pts); idx = np.arange(n)
    trauma = [j for j, t in enumerate(tiers) if t in ("L1","L2")]
    summary, maps = [], {}
    for sh, shift in enumerate(("day","night")):
        door = np.array([DOOR[t][sh] for t in tiers])
        second = HANDOVER + back + DOOR["L1"][sh]
        for sev in P:
            prior = np.array([P[sev][t][sh] for t in tiers])
            et = p2h + door + (1-prior)*second
            choice = {"nearest": p2h.argmin(1),
                      "nearest_trauma": np.array(trauma)[p2h[:, trauma].argmin(1)],
                      "zerobounce": et.argmin(1)}
            row = dict(shift=shift, severity=sev)
            for k, j in choice.items():
                row[f"{k}_median_min"] = round(float(np.median(et[idx, j])), 1)
                row[f"{k}_gap_km"] = int((et[idx, j] > GAP_MIN).sum()*2)
            summary.append(row)
            if sev == "severe":
                maps[shift] = [dict(lat=pts.lat[i], lon=pts.lon[i], km=float(pts.km_marker[i]),
                    near=html.escape(hos['name'][choice['nearest'][i]]), nm=round(float(et[i, choice['nearest'][i]]), 2),
                    zb=html.escape(hos['name'][choice['zerobounce'][i]]), zm=round(float(et[i, choice['zerobounce'][i]]), 2))
                    for i in range(n)]
                if shift == "night":
                    base = et.min(1); ups = []
                    for j, t in enumerate(tiers):
                        if t in ("L1","L2"): continue
                        new = np.minimum(base, p2h[:, j] + DOOR["L2"][1] + (1-DEFAULT_UPGRADE_NIGHT_PROB)*second[j])
                        ups.append(dict(hospital=hos['name'][j], tier=t,
                            gap_km_removed=int(((base > GAP_MIN).sum()-(new > GAP_MIN).sum())*2),
                            avg_min_saved=round(float((base-new).mean()), 2)))
                    up = pd.DataFrame(ups, columns=["hospital","tier","gap_km_removed","avg_min_saved"])
                    # Track DHH Jajpur what-if curve for the interactive map toggle + sensitivity table
                    jajpur_rows = [j for j in range(len(tiers)) if "district headquarters hospital, jajpur" in hos["name"][j].lower()]
                    if jajpur_rows:
                        jj = jajpur_rows[0]
                        jj_new = np.minimum(base, p2h[:, jj] + DOOR["L2"][1] + (1 - DEFAULT_UPGRADE_NIGHT_PROB) * second[jj])
                        maps["night_jajpur_upgrade"] = [
                            dict(
                                lat=pts.lat[i], lon=pts.lon[i], km=float(pts.km_marker[i]),
                                near=html.escape(hos["name"][choice["nearest"][i]]), nm=round(float(et[i, choice["nearest"][i]]), 2),
                                zb=html.escape(hos["name"][jj] if jj_new[i] < base[i] else hos["name"][choice["zerobounce"][i]]),
                                zm=round(float(jj_new[i]), 2),
                            )
                            for i in range(n)
                        ]
                        sens_rows = []
                        for prob in UPGRADE_NIGHT_PROBS:
                            alt = np.minimum(base, p2h[:, jj] + DOOR["L2"][1] + (1 - prob) * second[jj])
                            sens_rows.append(dict(
                                hospital=hos["name"][jj],
                                assumed_night_prob=prob,
                                remaining_gap_km=int((alt > GAP_MIN).sum() * 2),
                                gap_km_removed=int(((base > GAP_MIN).sum() - (alt > GAP_MIN).sum()) * 2),
                                avg_min_saved=round(float((base - alt).mean()), 2),
                            ))
                        pd.DataFrame(sens_rows).to_csv(OUT / "upgrade_sensitivity.csv", index=False)
                    up = up.sort_values(["gap_km_removed","avg_min_saved"], ascending=False).head(10)
                    up.to_csv(OUT/"what_if_upgrades.csv", index=False)
                    sens = stress(p2h, choice, second, door, prior, sev, np.random.default_rng(42))
                    sens.to_csv(OUT/"stress_test.csv", index=False)
    s = pd.DataFrame(summary); s.to_csv(OUT/"summary.csv", index=False)
    hosp_json = [
        dict(name=html.escape(str(r["name"])), lat=float(r["lat"]), lon=float(r["lon"]),
             tier=str(r["tier"]), verified=str(r.get("verified", "no")))
        for _, r in hos.iterrows()
    ]
    map_html = MAP.replace("__DATA__", json.dumps(maps)).replace("__HOSPITALS__", json.dumps(hosp_json))
    (OUT / "gap_map.html").write_text(map_html, encoding="utf-8")
    print("\nFacilities by tier:", hos.tier.value_counts().to_dict())
    print("\nMODEL ESTIMATES (assumption-based, not field results)\n", s.T.to_string())
    print("\nNIGHT UPGRADES\n", up.to_string(index=False))
    print("\nSTRESS TEST, night severe\n", sens.to_string(index=False))
    bad = int((hos.verified.astype(str).str.lower().ne("yes") & hos.tier.isin(["L1","L2"])).sum())
    if bad: print(f"\nWARNING: {bad} L1/L2 hubs are UNVERIFIED. Check data/hubs.csv before quoting numbers.")

MAP = '<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="utf-8">\n  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n  <title>ZeroBounce 108 — NH-16 Gap Map</title>\n  <link rel="preconnect" href="https://fonts.googleapis.com">\n  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n  <link href="https://fonts.googleapis.com/css2?family=Overpass:wght@400;500;600;700;800&display=swap" rel="stylesheet">\n  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="">\n  <style>\n    :root {\n      --topbar: #101d2b;\n      --topbar-active: #344454;\n      --text: #101820;\n      --text-muted: #3d4952;\n      --border: #b8c2c9;\n      --border-light: #dce2e7;\n      --bg-map: #eaeeef;\n      --primary: #0057b8;\n      --danger: #c4281c;\n      --warn: #d97706;\n      --ok: #16a34a;\n      --warn-bg: #fff0d1;\n      --warn-border: #c98a18;\n      --font: "Overpass", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;\n    }\n    *, *::before, *::after { box-sizing: border-box; }\n    html, body {\n      margin: 0;\n      padding: 0;\n      height: 100%;\n      font-family: var(--font);\n      color: var(--text);\n      background: #ffffff;\n      -webkit-font-smoothing: antialiased;\n    }\n    .tabular { font-variant-numeric: tabular-nums; }\n    .sep { display: inline-block; margin: 0 0.38em; opacity: 0.72; font-weight: 600; }\n    .shell { display: flex; flex-direction: column; height: 100vh; min-height: 100vh; }\n\n    /* Matching dark top bar */\n    .topbar {\n      background: var(--topbar);\n      color: #ffffff;\n      min-height: 54px;\n      padding: 8px 18px;\n      display: flex;\n      align-items: center;\n      justify-content: space-between;\n      gap: 14px;\n      flex-wrap: wrap;\n      flex-shrink: 0;\n    }\n    .topbar-left {\n      display: flex;\n      align-items: center;\n      flex-wrap: wrap;\n      font-size: 0.94rem;\n      color: #e6ecf0;\n    }\n    .topbar-left .sep { color: #96a7b6; opacity: 1; }\n    .brand {\n      font-size: 1.12rem;\n      font-weight: 800;\n      color: #ffffff;\n      text-decoration: none;\n      white-space: nowrap;\n    }\n    .topbar-nav { display: flex; align-items: center; gap: 4px; }\n    .nav-link {\n      display: inline-flex;\n      align-items: center;\n      min-height: 36px;\n      padding: 0 12px;\n      border-radius: 4px;\n      color: #dce4ea;\n      text-decoration: none;\n      font-size: 0.88rem;\n      font-weight: 600;\n      white-space: nowrap;\n    }\n    .nav-link:hover { background: rgba(255, 255, 255, 0.12); color: #ffffff; }\n    .nav-link--active { background: var(--topbar-active); color: #ffffff; }\n\n    .main {\n      flex: 1 1 auto;\n      display: grid;\n      grid-template-columns: minmax(0, 1fr) 348px;\n      min-height: 0;\n    }\n    #m { width: 100%; height: 100%; background: var(--bg-map); }\n    .leaflet-container { font-family: var(--font); background: var(--bg-map); }\n    .leaflet-tile-pane.tiles-muted { filter: grayscale(1) brightness(1.07) contrast(0.82); opacity: 0.68; }\n\n    /* Tier shape icons (neutral slate so color stays dedicated to travel-time gaps) */\n    .tier-icon-wrap { background: transparent; border: none; }\n    .shape-diamond {\n      width: 12px; height: 12px;\n      background: #101d2b; border: 2px solid #ffffff;\n      transform: rotate(45deg);\n      box-shadow: 0 1px 2px rgba(16, 24, 32, 0.35);\n    }\n    .shape-square {\n      width: 11px; height: 11px;\n      background: #334155; border: 2px solid #ffffff;\n      box-shadow: 0 1px 2px rgba(16, 24, 32, 0.3);\n    }\n    .shape-triangle {\n      width: 0; height: 0;\n      border-left: 7px solid transparent;\n      border-right: 7px solid transparent;\n      border-bottom: 12px solid #1e293b;\n      filter: drop-shadow(0 0 1px #ffffff) drop-shadow(0 1px 1px rgba(16, 24, 32, 0.35));\n    }\n\n    /* Side Control Panel */\n    .panel {\n      background: #ffffff;\n      border-left: 1px solid var(--border);\n      padding: 16px 18px;\n      overflow-y: auto;\n      display: flex;\n      flex-direction: column;\n      gap: 13px;\n    }\n    .panel h1 { margin: 0; font-size: 1.24rem; font-weight: 800; line-height: 1.2; }\n    .panel-sub { margin: 2px 0 0; font-size: 0.86rem; font-weight: 600; color: var(--text-muted); }\n\n    .control-group { display: flex; flex-direction: column; gap: 7px; }\n    .group-label {\n      font-size: 0.78rem;\n      font-weight: 700;\n      text-transform: uppercase;\n      letter-spacing: 0.04em;\n      color: var(--text-muted);\n    }\n    .seg-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }\n    button {\n      font-family: var(--font);\n      min-height: 44px;\n      padding: 8px 12px;\n      border: 1px solid var(--border);\n      border-radius: 6px;\n      background: #ffffff;\n      color: var(--text);\n      font-weight: 700;\n      font-size: 0.92rem;\n      cursor: pointer;\n    }\n    button:hover { border-color: var(--topbar); }\n    button.active {\n      background: var(--topbar);\n      border-color: var(--topbar);\n      color: #ffffff;\n    }\n    .whatif-wrap {\n      padding: 11px 12px;\n      border: 1px solid var(--border);\n      border-radius: 6px;\n      background: #f4f6f8;\n      display: flex;\n      flex-direction: column;\n      gap: 8px;\n    }\n    .whatif-btn.active {\n      background: var(--primary);\n      border-color: var(--primary);\n      color: #ffffff;\n    }\n    .delta-text {\n      font-size: 0.83rem;\n      font-weight: 600;\n      color: var(--text-muted);\n      line-height: 1.4;\n    }\n    .delta-text--active { color: #093566; font-weight: 700; }\n\n    .summary-card {\n      border: 1px solid var(--border);\n      border-radius: 6px;\n      padding: 11px 12px;\n      background: #f4f6f8;\n      display: flex;\n      flex-direction: column;\n      gap: 4px;\n    }\n    .summary-big {\n      font-size: 1.45rem;\n      font-weight: 800;\n      color: var(--danger);\n      line-height: 1.1;\n    }\n    .summary-big--improved { color: #166534; }\n    .summary-sub { font-size: 0.83rem; font-weight: 600; color: var(--text-muted); line-height: 1.35; }\n\n    .legend {\n      border-top: 1px solid var(--border-light);\n      padding-top: 12px;\n      display: flex;\n      flex-direction: column;\n      gap: 10px;\n      font-size: 0.84rem;\n      font-weight: 600;\n      color: var(--text);\n    }\n    .legend-row { display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center; }\n    .legend-item { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }\n    .lg-color { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }\n    .lg-diamond { width: 10px; height: 10px; background: #101d2b; transform: rotate(45deg); display: inline-block; }\n    .lg-square { width: 10px; height: 10px; background: #334155; display: inline-block; }\n    .lg-triangle {\n      width: 0; height: 0;\n      border-left: 6px solid transparent; border-right: 6px solid transparent; border-bottom: 10px solid #1e293b;\n      display: inline-block;\n    }\n    .lg-dot { width: 7px; height: 7px; border-radius: 50%; background: #64748b; display: inline-block; }\n\n    .route-box {\n      border: 1px solid var(--border);\n      border-radius: 6px;\n      padding: 11px 12px;\n      background: #ffffff;\n      font-size: 0.86rem;\n      line-height: 1.48;\n      color: var(--text);\n    }\n    .route-box--warn {\n      background: var(--warn-bg);\n      border-color: var(--warn-border);\n      color: #362200;\n      font-weight: 600;\n    }\n    .route-title { font-weight: 800; margin-bottom: 4px; }\n    .route-saved { color: #166534; font-weight: 800; margin-top: 4px; }\n\n    .popup-box { font-family: var(--font); font-size: 0.84rem; line-height: 1.4; }\n    .popup-title { font-weight: 800; margin-bottom: 3px; }\n\n    @media (max-width: 900px) {\n      .shell { height: auto; }\n      .main { grid-template-columns: 1fr; }\n      #m { height: 420px; }\n      .panel { border-left: none; border-top: 1px solid var(--border); }\n    }\n  </style>\n</head>\n<body>\n  <div class="shell">\n    <header class="topbar">\n      <div class="topbar-left">\n        <a class="brand" id="brandLink" href="/index.html">ZeroBounce 108</a>\n        <span class="sep" aria-hidden="true">·</span>\n        <span>NH-16 Gap Map</span>\n      </div>\n      <nav class="topbar-nav" aria-label="Primary">\n        <a class="nav-link" id="dispatchLink" href="/index.html">Dispatch</a>\n        <a class="nav-link" id="erLink" href="/er.html">ER screen</a>\n        <a class="nav-link nav-link--active" href="/maps/gap_map.html">Gap map</a>\n      </nav>\n    </header>\n\n    <div class="main">\n      <div id="m" aria-label="NH-16 travel-time gap map"></div>\n\n      <aside class="panel" aria-label="Gap map controls and summary">\n        <div>\n          <h1>Severe Trauma Access</h1>\n          <p class="panel-sub">Modelled corridor time to definitive care</p>\n        </div>\n\n        <div class="summary-card">\n          <div class="group-label">Corridor coverage gap</div>\n          <div class="summary-big tabular" id="gapSummaryMain">—</div>\n          <div class="summary-sub tabular" id="gapSummarySub">—</div>\n        </div>\n\n        <div class="control-group">\n          <div class="group-label">Shift</div>\n          <div class="seg-row">\n            <button type="button" id="b-day">Day</button>\n            <button type="button" id="b-night">Night</button>\n          </div>\n        </div>\n\n        <div class="whatif-wrap">\n          <div class="group-label">Scenario toggle</div>\n          <button type="button" class="whatif-btn" id="b-up" aria-pressed="false">What-if: Jajpur DH (Night)</button>\n          <div class="delta-text tabular" id="deltaText"></div>\n        </div>\n\n        <div class="legend">\n          <div>\n            <div class="group-label" style="margin-bottom:6px">Corridor travel-time gap (color)</div>\n            <div class="legend-row">\n              <span class="legend-item"><span class="lg-color" style="background:#16a34a"></span>&le;45 min</span>\n              <span class="legend-item"><span class="lg-color" style="background:#d97706"></span>45–60 min</span>\n              <span class="legend-item"><span class="lg-color" style="background:#c4281c"></span>&gt;60 min</span>\n            </div>\n          </div>\n          <div>\n            <div class="group-label" style="margin-bottom:6px">Hospital tier (shape)</div>\n            <div class="legend-row">\n              <span class="legend-item"><span class="lg-diamond"></span>L1</span>\n              <span class="legend-item"><span class="lg-square"></span>L2</span>\n              <span class="legend-item"><span class="lg-triangle"></span>DH</span>\n              <span class="legend-item"><span class="lg-dot"></span>CHC / PHC / H</span>\n            </div>\n          </div>\n        </div>\n\n        <div class="route-box" id="routeBox"></div>\n      </aside>\n    </div>\n  </div>\n\n  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>\n  <script>\n    (function () {\n      "use strict";\n\n      const D = __DATA__;\n      const H = __HOSPITALS__;\n\n      // Keep all navigation on the FastAPI server (port 8000) when served by backend\n      const isServedByBackend = location.port === "8000" || location.pathname.indexOf("/maps/") !== -1;\n      const uiBase = isServedByBackend ? "/" : "../ui/";\n      const routeEndpoint = isServedByBackend ? "/api/route" : "http://127.0.0.1:8000/api/route";\n      document.getElementById("brandLink").href = uiBase + "index.html";\n      document.getElementById("dispatchLink").href = uiBase + "index.html";\n      document.getElementById("erLink").href = uiBase + "er.html";\n\n      function el(tag, className, text) {\n        const node = document.createElement(tag);\n        if (className) node.className = className;\n        if (text !== undefined && text !== null) node.textContent = String(text);\n        return node;\n      }\n\n      function appendSep(parent) {\n        const s = el("span", "sep", "·");\n        s.setAttribute("aria-hidden", "true");\n        parent.appendChild(s);\n      }\n\n      function appendJoined(parent, parts) {\n        parts.forEach(function (part, idx) {\n          if (idx > 0) appendSep(parent);\n          parent.appendChild(document.createTextNode(String(part)));\n        });\n      }\n\n      const map = L.map("m", { zoomControl: true, attributionControl: true });\n      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {\n        attribution: "&copy; OpenStreetMap contributors",\n        maxZoom: 18,\n      }).addTo(map);\n      if (map.getPane("tilePane")) {\n        map.getPane("tilePane").classList.add("tiles-muted");\n      }\n\n      const g = L.layerGroup().addTo(map);\n      const routeLayer = L.layerGroup().addTo(map);\n\n      // Base NH-16 polyline + auto-fit bounds with padding [40, 40]\n      const nhPoints = D.day.map(function (p) { return [p.lat, p.lon]; });\n      L.polyline(nhPoints, { color: "#64748b", weight: 3, opacity: 0.72 }).addTo(map);\n      if (nhPoints.length > 1) {\n        map.fitBounds(L.latLngBounds(nhPoints), { padding: [40, 40] });\n      }\n\n      // Marker shapes for hospital tiers (keeps color strictly for travel-time gaps)\n      function makeTierIcon(tier) {\n        const wrap = document.createElement("div");\n        if (tier === "L1") {\n          wrap.appendChild(el("div", "shape-diamond"));\n          return L.divIcon({ className: "tier-icon-wrap", html: wrap, iconSize: [12, 12], iconAnchor: [6, 6] });\n        }\n        if (tier === "L2") {\n          wrap.appendChild(el("div", "shape-square"));\n          return L.divIcon({ className: "tier-icon-wrap", html: wrap, iconSize: [11, 11], iconAnchor: [5.5, 5.5] });\n        }\n        if (tier === "DH") {\n          wrap.appendChild(el("div", "shape-triangle"));\n          return L.divIcon({ className: "tier-icon-wrap", html: wrap, iconSize: [14, 12], iconAnchor: [7, 10] });\n        }\n        return null;\n      }\n\n      function buildHospitalPopup(h) {\n        const box = el("div", "popup-box");\n        box.appendChild(el("div", "popup-title", h.name));\n        const meta = el("div", "");\n        appendJoined(meta, ["Tier: " + h.tier, "Verified: " + h.verified]);\n        box.appendChild(meta);\n        return box;\n      }\n\n      H.forEach(function (h) {\n        const icon = makeTierIcon(h.tier);\n        if (icon) {\n          L.marker([h.lat, h.lon], { icon: icon, zIndexOffset: h.tier === "L1" ? 500 : 400 })\n            .bindPopup(buildHospitalPopup(h))\n            .addTo(map);\n        } else {\n          L.circleMarker([h.lat, h.lon], {\n            radius: 3.5,\n            color: "#ffffff",\n            weight: 1,\n            fillColor: "#64748b",\n            fillOpacity: 0.9,\n          })\n            .bindPopup(buildHospitalPopup(h))\n            .addTo(map);\n        }\n      });\n\n      function computeStats(arr) {\n        const over60Km = arr.filter(function (p) { return p.zm > 60; }).length * 2;\n        const nearOver60Km = arr.filter(function (p) { return p.nm > 60; }).length * 2;\n        const sorted = arr.map(function (p) { return p.zm; }).sort(function (a, b) { return a - b; });\n        const mid = Math.floor(sorted.length / 2);\n        const medVal = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;\n        const med = medVal.toFixed(1);\n        const mean = arr.reduce(function (s, p) { return s + p.zm; }, 0) / arr.length;\n        return { over60Km: over60Km, nearOver60Km: nearOver60Km, med: med, mean: mean };\n      }\n\n      const stats = {\n        day: computeStats(D.day),\n        night: computeStats(D.night),\n        night_jajpur_upgrade: computeStats(D.night_jajpur_upgrade),\n      };\n\n      const btnDay = document.getElementById("b-day");\n      const btnNight = document.getElementById("b-night");\n      const btnUp = document.getElementById("b-up");\n      const gapSummaryMain = document.getElementById("gapSummaryMain");\n      const gapSummarySub = document.getElementById("gapSummarySub");\n      const deltaText = document.getElementById("deltaText");\n      const routeBox = document.getElementById("routeBox");\n\n      let currentShift = "day";\n      let jajpurWhatIf = false;\n\n      function resetRouteBoxPrompt() {\n        routeBox.className = "route-box";\n        routeBox.replaceChildren();\n        routeBox.appendChild(el("div", "route-title", "Click anywhere along NH-16"));\n        routeBox.appendChild(document.createTextNode("Run a live routing comparison for that crash location."));\n      }\n\n      function buildCorridorPopup(p) {\n        const box = el("div", "popup-box tabular");\n        box.appendChild(el("div", "popup-title", "NH-16 km " + p.km));\n        box.appendChild(el("div", "", "Nearest: " + p.near + " (" + Number(p.nm).toFixed(1) + " min est.)"));\n        box.appendChild(el("div", "", "ZeroBounce: " + p.zb + " (" + Number(p.zm).toFixed(1) + " min est.)"));\n        return box;\n      }\n\n      function renderCurrent() {\n        const key = jajpurWhatIf ? "night_jajpur_upgrade" : currentShift;\n        btnDay.classList.toggle("active", !jajpurWhatIf && currentShift === "day");\n        btnNight.classList.toggle("active", jajpurWhatIf || currentShift === "night");\n        btnUp.classList.toggle("active", jajpurWhatIf);\n        btnUp.setAttribute("aria-pressed", String(jajpurWhatIf));\n\n        const st = stats[key];\n        gapSummaryMain.textContent = st.over60Km + " km > 60 min";\n        gapSummaryMain.classList.toggle("summary-big--improved", jajpurWhatIf);\n\n        gapSummarySub.textContent = "";\n        appendJoined(gapSummarySub, [\n          "Median " + st.med + " min est.",\n          "Nearest-only: " + st.nearOver60Km + " km > 60 min",\n        ]);\n\n        const nightSt = stats.night;\n        const upSt = stats.night_jajpur_upgrade;\n        const kmRemoved = nightSt.over60Km - upSt.over60Km;\n        const avgSaved = (nightSt.mean - upSt.mean).toFixed(2);\n        deltaText.textContent = "";\n        if (jajpurWhatIf) {\n          deltaText.className = "delta-text delta-text--active tabular";\n          appendJoined(deltaText, [\n            "Before: " + nightSt.over60Km + " km > 60 min",\n            "After: " + upSt.over60Km + " km (−" + kmRemoved + " km)",\n            avgSaved + " min avg saved",\n          ]);\n        } else if (currentShift === "night") {\n          deltaText.className = "delta-text tabular";\n          appendJoined(deltaText, [\n            "Baseline: " + nightSt.over60Km + " km > 60 min",\n            "Upgrade cuts " + kmRemoved + " km (−" + avgSaved + " min avg)",\n          ]);\n        } else {\n          deltaText.className = "delta-text";\n          deltaText.textContent = "Night-shift scenario only — switch to Night or toggle above to compare.";\n        }\n\n        g.clearLayers();\n        D[key].forEach(function (p) {\n          const color = p.zm <= 45 ? "#16a34a" : p.zm <= 60 ? "#d97706" : "#c4281c";\n          L.circleMarker([p.lat, p.lon], {\n            radius: 5.5,\n            color: color,\n            fillColor: color,\n            fillOpacity: 0.88,\n            weight: 1,\n          })\n            .bindPopup(buildCorridorPopup(p))\n            .addTo(g);\n        });\n      }\n\n      btnDay.addEventListener("click", function () {\n        currentShift = "day";\n        jajpurWhatIf = false;\n        renderCurrent();\n      });\n      btnNight.addEventListener("click", function () {\n        currentShift = "night";\n        jajpurWhatIf = false;\n        renderCurrent();\n      });\n      btnUp.addEventListener("click", function () {\n        jajpurWhatIf = !jajpurWhatIf;\n        if (jajpurWhatIf) currentShift = "night";\n        renderCurrent();\n      });\n\n      map.on("click", async function (e) {\n        routeBox.className = "route-box";\n        routeBox.textContent = "Checking corridor routing comparison…";\n        try {\n          const res = await fetch(routeEndpoint, {\n            method: "POST",\n            headers: { "Content-Type": "application/json" },\n            body: JSON.stringify({\n              lat: e.latlng.lat,\n              lon: e.latlng.lng,\n              severity: "severe",\n              shift: currentShift,\n            }),\n          });\n          const d = await res.json();\n          if (!res.ok) {\n            routeBox.className = "route-box route-box--warn";\n            routeBox.textContent = d && d.detail ? String(d.detail) : "Location is outside the supported NH-16 corridor.";\n            return;\n          }\n          routeLayer.clearLayers();\n          const rec = d.recommendation;\n          const near = d.baselines.nearest_hospital;\n          L.circleMarker([e.latlng.lat, e.latlng.lng], {\n            radius: 7,\n            color: "#c4281c",\n            fillColor: "#ffffff",\n            weight: 3,\n          }).addTo(routeLayer);\n          L.polyline([[e.latlng.lat, e.latlng.lng], [near.lat, near.lon]], {\n            color: "#c4281c",\n            dashArray: "6,6",\n            weight: 2.5,\n          }).addTo(routeLayer);\n          L.polyline([[e.latlng.lat, e.latlng.lng], [rec.lat, rec.lon]], {\n            color: "#0057b8",\n            weight: 4,\n          }).addTo(routeLayer);\n\n          routeBox.className = "route-box tabular";\n          routeBox.replaceChildren();\n          const title = el("div", "route-title");\n          appendJoined(title, ["NH-16 km " + d.snapped_corridor_km, d.shift, "severe"]);\n          routeBox.appendChild(title);\n          routeBox.appendChild(\n            el("div", "", "Nearest: " + near.name + " (" + near.tier + ") — " + Math.round(near.expected_definitive_min) + " min est.")\n          );\n          routeBox.appendChild(\n            el("div", "", "Recommended: " + rec.name + " (" + rec.tier + ") — " + Math.round(rec.expected_definitive_min) + " min est.")\n          );\n          routeBox.appendChild(\n            el("div", "route-saved", "Saved: " + Math.round(d.minutes_saved_vs_nearest) + " min vs nearest (est.)")\n          );\n        } catch (_) {\n          routeBox.className = "route-box route-box--warn";\n          routeBox.textContent = "Live routing is currently unavailable. Ensure the dispatch backend is running on port 8000.";\n        }\n      });\n\n      resetRouteBoxPrompt();\n      renderCurrent();\n    })();\n  </script>\n</body>\n</html>'

if __name__ == "__main__": main()