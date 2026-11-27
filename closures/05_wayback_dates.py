"""05: WHEN did each store's ODP locator page die? (Wayback Machine snapshots)

c01 only shows a page is gone in Nov 2026, which cannot separate "closed when the feed stopped" from
"feed stopped, store closed later". Here, for each store page, we read archived snapshots and find
  last_live  = latest snapshot whose title is 'Office Supplies in <City>' (store page)
  first_gone = earliest later snapshot that redirects to 'Locations/Store Directory'
and compare that bracket with the week sales stop in our data.
Stores: 35 stoppers (c02), 9 CA stores with the Dec-2025 feed gap, 15 comp controls (c01).
Output: output/05_wayback.csv
Fetches the Internet Archive (~30 min); the run used in the analysis (2026-11-26) is cached in output/05_wayback.csv.
"""
import re, subprocess, time
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent / "output"
ROOT = Path(__file__).resolve().parents[1]
st = pd.read_csv(ROOT / "analysis/data/full_clean/stores_clean.csv")
c01 = pd.read_csv(OUT / "02_locator_check.csv")
ev = pd.read_csv(OUT / "03_closure_events.csv")
GAP = [917, 922, 943, 952, 2175, 6235, 6336]  # returned after Dec-2025 feed gap (2210, 2256 already in c01)


def get(url, tries=3):
    for k in range(tries):
        r = subprocess.run(["curl", "-s", "-m", "45", "-L", url], capture_output=True, text=True, errors="ignore").stdout
        if r:
            return r
        time.sleep(3 * (k + 1))
    return ""


def kind(html):
    t = re.search(r"<title>([^<]*)", html); t = t.group(1) if t else ""
    if t.startswith("Office Supplies in"):
        return "live", t
    if "Store Directory" in t:
        return "gone", t
    return "other", t


def slugs(sid):
    r = st.set_index("store_id").loc[sid]
    out = []
    for c in dict.fromkeys([r.city, r.city_clean]):
        out.append(f"officedepot.com/storelocator/{r.state.lower()}/{c.lower().replace('.', '').replace(' ', '-')}/office-depot-{sid}")
    return out


rows = []
targets = [(s, g) for s, g in zip(c01.store_id, c01.group)] + [(s, "tracking_gap_returned") for s in GAP]
for sid, grp in targets:
    snaps = []
    for u in slugs(sid):
        cdx = get(f"http://web.archive.org/cdx/search/cdx?url={u}&fl=timestamp,statuscode&from=2024&collapse=timestamp:6")
        snaps = [(l.split()[0], u) for l in cdx.splitlines() if l.strip()]
        if snaps:
            break
        time.sleep(1)
    stop = ev.set_index("store_id").close_week.get(sid, None)
    res = dict(store_id=sid, group=grp, data_stop=stop, n_snaps=len(snaps), last_live=None, first_gone=None, titles="")
    seen = []
    # walk snapshots newest -> oldest until we have found a live page (and the gone page after it)
    for ts, u in reversed(snaps):
        k, t = kind(get(f"http://web.archive.org/web/{ts}id_/https://www.{u}"))
        seen.append(f"{ts[:8]}:{k}")
        if k == "gone":
            res["first_gone"] = ts[:8]
        elif k == "live":
            res["last_live"] = ts[:8]; break
        time.sleep(1)
    res["titles"] = " ".join(seen)
    rows.append(res); print(res, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "05_wayback.csv", index=False)
