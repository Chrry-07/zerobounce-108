"""ZeroBounce-108: capability-aware trauma routing SIMULATION, NH-16 Odisha.
Run: python zerobounce.py   (first run needs internet; later runs use data/ cache)"""
import csv, hashlib, html, json, math, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd, requests

DATA, OUT = Path("data"), Path("outputs")
UA = {"User-Agent": "ZeroBounce108-hackathon/2.0"}
OSRM = "https://router.project-osrm.org"
HDX = ("https://production-raw-data-api.s3.amazonaws.com/ISO3/IND/health_facilities/"
       "hotosm_ind_health_facilities_osm_geojson.zip")
TOWNS = [(20.1820,85.6220),(20.2961,85.8245),(20.4625,85.8830),(20.7030,86.1130),(21.0574,86.5010)]

# ---- ASSUMPTIONS: chosen by the team, NOT measured. Say so in README and deck. ----
# chance a facility can definitively treat the patient: (day, night)
P = {"severe":   {"L1":(.97,.95),"L2":(.80,.65),"DH":(.50,.30),"H":(.30,.20),"CHC":(.10,.05),"PHC":(.02,.01)},
     "moderate": {"L1":(.98,.96),"L2":(.92,.84),"DH":(.75,.55),"H":(.60,.45),"CHC":(.40,.22),"PHC":(.15,.05)}}
DOOR = {"L1":(12,18),"L2":(16,24),"DH":(22,35),"H":(22,35),"CHC":(28,42),"PHC":(30,45)}  # minutes
HANDOVER = 25      # minutes lost before a second transfer leaves
HALF_LIFE = 6      # hours; router's trust in a status report halves
GAP_MIN = 60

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
                    near=html.escape(hos['name'][choice['nearest'][i]]), nm=round(float(et[i, choice['nearest'][i]])),
                    zb=html.escape(hos['name'][choice['zerobounce'][i]]), zm=round(float(et[i, choice['zerobounce'][i]])))
                    for i in range(n)]
                if shift == "night":
                    base = et.min(1); ups = []
                    for j, t in enumerate(tiers):
                        if t in ("L1","L2"): continue
                        new = np.minimum(base, p2h[:, j] + DOOR["L2"][1] + (1-.92)*second[j])
                        ups.append(dict(hospital=hos['name'][j], tier=t,
                            gap_km_removed=int(((base > GAP_MIN).sum()-(new > GAP_MIN).sum())*2),
                            avg_min_saved=round(float((base-new).mean()), 2)))
                    up = pd.DataFrame(ups, columns=["hospital","tier","gap_km_removed","avg_min_saved"])
                    # Track DHH Jajpur what-if curve for the interactive map toggle
                    jajpur_rows = [j for j in range(len(tiers)) if "district headquarters hospital, jajpur" in hos["name"][j].lower()]
                    if jajpur_rows:
                        jj = jajpur_rows[0]
                        jj_new = np.minimum(base, p2h[:, jj] + DOOR["L2"][1] + (1 - 0.92) * second[jj])
                        maps["night_jajpur_upgrade"] = [
                            dict(
                                lat=pts.lat[i], lon=pts.lon[i], km=float(pts.km_marker[i]),
                                near=html.escape(hos["name"][choice["nearest"][i]]), nm=round(float(et[i, choice["nearest"][i]])),
                                zb=html.escape(hos["name"][jj] if jj_new[i] < base[i] else hos["name"][choice["zerobounce"][i]]),
                                zm=round(float(jj_new[i])),
                            )
                            for i in range(n)
                        ]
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

MAP = """<!doctype html><meta charset="utf-8"><title>ZeroBounce-108 | NH-16 Gap Map & Live Router</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
  body{margin:0;font-family:system-ui,-apple-system,sans-serif}
  #m{height:100vh}
  #p{position:fixed;top:12px;right:12px;z-index:999;background:rgba(17,24,39,.94);color:#f9fafb;
     padding:14px;border-radius:10px;width:305px;font-size:12px;box-shadow:0 8px 24px rgba(0,0,0,.35)}
  #p h3{margin:0 0 6px;font-size:15px}
  .row{display:flex;gap:6px;margin:8px 0}
  button{flex:1;padding:6px 8px;border:0;border-radius:6px;cursor:pointer;font-weight:600;font-size:11px;background:#374151;color:#fff}
  button.active{background:#2563eb}
  .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
  #routeBox{margin-top:8px;padding:8px;background:#1f2937;border-radius:6px;line-height:1.5}
</style>
<div id="m"></div>
<div id="p">
  <h3>ZeroBounce-108: NH-16 Gap Map</h3>
  <div style="color:#d1d5db">Severe trauma modelled time to definitive care</div>
  <div class="row">
    <button id="b-day" class="active" onclick="show('day')">Day</button>
    <button id="b-night" onclick="show('night')">Night</button>
    <button id="b-up" onclick="show('night_jajpur_upgrade')">What-If: Jajpur DH</button>
  </div>
  <div style="line-height:1.7">
    <div><span class="dot" style="background:#16a34a"></span>&le;45 min &nbsp;<span class="dot" style="background:#f59e0b"></span>45-60 min &nbsp;<span class="dot" style="background:#dc2626"></span>&gt;60 min gap</div>
    <div><span class="dot" style="background:#2563eb"></span>L1 &nbsp;<span class="dot" style="background:#0d9488"></span>L2 &nbsp;<span class="dot" style="background:#a855f7"></span>DH &nbsp;<span class="dot" style="background:#9ca3af"></span>CHC/PHC/H</div>
  </div>
  <div id="routeBox"><b>Click anywhere along NH-16</b> to run live <code>/api/route</code> comparison (when FastAPI is running).</div>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const D=__DATA__, H=__HOSPITALS__;
const map=L.map('m').setView([20.62,86.05],9);
const g=L.layerGroup().addTo(map), routeLayer=L.layerGroup().addTo(map);
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'&copy; OpenStreetMap contributors'}).addTo(map);

const hCol={L1:'#2563eb',L2:'#0d9488',DH:'#a855f7',CHC:'#9ca3af',PHC:'#6b7280',H:'#9ca3af'};
H.forEach(h=>{
  const major=(h.tier==='L1'||h.tier==='L2'||h.tier==='DH');
  L.circleMarker([h.lat,h.lon],{radius:major?8:4.5,color:'#fff',weight:1.5,fillColor:hCol[h.tier]||'#6b7280',fillOpacity:.95})
   .bindPopup(`<b>${h.name}</b><br>Tier: <b>${h.tier}</b> | Verified: <b>${h.verified}</b>`).addTo(map);
});

let currentShift='day';
function show(k){
  if(!D[k]) return;
  currentShift=(k==='day')?'day':'night';
  ['b-day','b-night','b-up'].forEach(id=>document.getElementById(id).classList.remove('active'));
  document.getElementById(k==='day'?'b-day':k==='night'?'b-night':'b-up').classList.add('active');
  g.clearLayers();
  D[k].forEach(p=>L.circleMarker([p.lat,p.lon],{
    radius:5.5,color:p.zm<=45?'#16a34a':p.zm<=60?'#f59e0b':'#dc2626',fillOpacity:.8,weight:1
  }).bindPopup(`<b>NH-16 km ${p.km}</b><br><b>Nearest:</b> ${p.near} (${p.nm} min)<br><b>ZeroBounce:</b> ${p.zb} (${p.zm} min)`).addTo(g));
}

map.on('click', async e=>{
  const box=document.getElementById('routeBox');
  box.innerHTML='Querying <code>POST /api/route</code>...';
  try{
    const res=await fetch('/api/route',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({lat:e.latlng.lat,lon:e.latlng.lng,severity:'severe',shift:currentShift})
    });
    const d=await res.json();
    if(!res.ok){ box.innerHTML=`<span style="color:#fca5a5">${d.detail||'Outside corridor'}</span>`; return; }
    routeLayer.clearLayers();
    const rec=d.recommendation, near=d.baselines.nearest_hospital;
    L.circleMarker([e.latlng.lat,e.latlng.lng],{radius:7,color:'#ef4444',fillColor:'#fff',weight:3}).addTo(routeLayer);
    L.polyline([[e.latlng.lat,e.latlng.lng],[near.lat,near.lon]],{color:'#f87171',dashArray:'6,6',weight:2.5}).addTo(routeLayer);
    L.polyline([[e.latlng.lat,e.latlng.lng],[rec.lat,rec.lon]],{color:'#34d399',weight:4}).addTo(routeLayer);
    box.innerHTML=`<b>km ${d.snapped_corridor_km} (${d.shift}, severe)</b><br>`+
      `Nearest: ${near.name} (${near.tier}) &rarr; <b>${near.expected_definitive_min} min</b><br>`+
      `ZeroBounce: <b>${rec.name} (${rec.tier})</b> &rarr; <b>${rec.expected_definitive_min} min</b><br>`+
      `Saved: <b style="color:#34d399">${d.minutes_saved_vs_nearest} min</b> | ${rec.status_note}`;
  }catch(_){
    box.innerHTML='Run <code>uvicorn api:app</code> and open <code>http://127.0.0.1:8000/maps/gap_map.html</code> for live click-to-route.';
  }
});
show('day');
</script>"""

if __name__ == "__main__": main()