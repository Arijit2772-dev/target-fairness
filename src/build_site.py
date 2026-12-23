"""Write docs/data.json for the interactive page."""
import json
from engine import *
r = pd.read_csv(ROOT/"results/territory_ptp_test.csv")
s = json.load(open(ROOT/"results/summary.json"))
D = {"methods": METHODS, "team": {b: TEAM[m] for b, m in FOCUS.items()}, "summary": s, "brands": {}}
for b, g in r.groupby("brand"):
    B = D["brands"][b] = {}
    for p, q in g.groupby("period"):
        h = q[q.method == "Historical"]
        B[p] = {"t": h.territory.tolist(), "actual": h.actual.round().astype(int).tolist(),
                "growth": h.growth.round(4).tolist(), "size": h["size"].round(3).tolist(), "share": h.mkt_share.round(4).tolist(),
                "goal": [q[q.method == m].target.round(1).tolist() for m in METHODS]}
t = pd.read_csv(ROOT/"results/method_summary_test.csv")
D["table"] = t.round(4).to_dict("records")
json.dump(D, open(ROOT/"docs/data.json", "w"), separators=(",", ":"))
