"""02: public verification of closures via Office Depot's store locator (officedepot.com/storelocator/<st>/<city>/office-depot-<id>).
store_id in the data = ODP store number (e.g. 2256 = 321 Rohnert Park Expressway). A live store page has the
title 'Office Supplies in <City>, <ST>'; a removed store redirects to the generic 'Locations/Store Directory' page.
Checks all 35 stores that stop reporting + 15 comp stores as a control (should all be live). Fetched 2026-11-24.
Output: output/02_locator_check.csv
Fetches live web pages; the run used in the analysis (2026-11-24) is cached in output/02_locator_check.csv -- do not re-run unless refreshing.
"""
import re, subprocess, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; OUT = Path(__file__).resolve().parent / "output"
st = pd.read_csv(ROOT / "analysis/data/full_clean/stores_clean.csv")
chk = pd.concat([st[st.closed_in_period].assign(group="stopped_reporting"),
                 st[st.comp_set != "non-comp"].sample(15, random_state=1).assign(group="comp_control")])
rows = []
for r in chk.itertuples():
    for city in dict.fromkeys([r.city, r.city_clean]):
        slug = city.lower().replace(".", "").replace(" ", "-")
        url = f"https://www.officedepot.com/storelocator/{r.state.lower()}/{slug}/office-depot-{r.store_id}"
        html = subprocess.run(["curl", "-s", "-m", "25", "-A", "Mozilla/5.0", url], capture_output=True, text=True, errors="ignore").stdout
        m = re.search(r"<title>([^<]*)", html); title = m.group(1) if m else ""
        live = title.startswith("Office Supplies in")
        addr = re.search(r'"streetAddress":"([^"]*)', html)
        if live: break
        time.sleep(0.5)
    rows.append(dict(store_id=r.store_id, group=r.group, city=r.city_clean, state=r.state, url=url, page_title=title[:60],
                     locator_live=live, street=addr.group(1) if (addr and live) else ""))
    print(rows[-1])
pd.DataFrame(rows).to_csv(OUT / "02_locator_check.csv", index=False)
d = pd.DataFrame(rows); print(d.groupby("group").locator_live.agg(["sum", "count"]))
