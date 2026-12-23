"""Run the whole study: back-test, fairness tests, method choice, floor/cap simulation, bootstrap."""
import json
from engine import *

OUT = ROOT / "results"
SPLIT = "2024Q4"      # methods are chosen on quarters up to here and judged on later ones


def choose(dev):
    """Per brand: the most accurate method that passes the R2 < 0.3 test, else the least biased one."""
    pick = {}
    for b, g in dev.groupby("brand"):
        ok = g[g.max_r2 < .3]
        pick[b] = ok.sort_values("wmape").method.iloc[0] if len(ok) else g.sort_values("max_r2").method.iloc[0]
    return pick


def bootstrap(r, a, b="Historical", n=2000, seed=7):
    """Resample territories; difference (a - b) in average WMAPE and in average growth R2 across brands."""
    rng = np.random.default_rng(seed)
    terr = sorted(r.territory.unique()); pos = {t: i for i, t in enumerate(terr)}
    W = rng.multinomial(len(terr), np.ones(len(terr))/len(terr), size=n).astype(float)
    W = np.vstack([np.ones(len(terr)), W])           # row 0 = the real sample
    tot = {}
    for m in (a, b):
        wm, rg = [], []
        for _, g in r[r.method == m].groupby("brand"):
            i = g.territory.map(pos).to_numpy()
            e = np.bincount(i, (g.target-g.actual).abs(), len(terr)); s = np.bincount(i, g.actual, len(terr))
            wm.append((W @ e) / (W @ s))
            t = g.assign(ptp=g.ptp.clip(0, 3)).groupby("territory")[["ptp", "growth"]].mean().reindex(terr)
            ok = t.ptp.notna().to_numpy(); w = W * ok; w = w / w.sum(1, keepdims=True)
            y, x = t.ptp.fillna(0).to_numpy(), t.growth.fillna(0).to_numpy()
            my, mx = w @ y, w @ x
            rg.append((w @ (x*y) - mx*my)**2 / ((w @ y**2 - my**2) * (w @ x**2 - mx**2)))
        tot[m] = np.mean(wm, 0), np.mean(rg, 0)
    res = {}
    for k, name in enumerate(("wmape", "growth_r2")):
        d = tot[a][k] - tot[b][k]
        res[name] = {"diff": d[0], "lo": np.quantile(d[1:], .025), "hi": np.quantile(d[1:], .975)}
    return res


def noise_level(r, n=500, seed=7):
    """Average max R2 expected when PTP is shuffled between territories, i.e. with no bias at all."""
    rng, vals = np.random.default_rng(seed), []
    g = r[r.method == "Historical"]
    for _, q in g.groupby("brand"):
        a = q.assign(ptp=q.ptp.clip(0, 3)).groupby("territory").agg({**{f: "mean" for f in FACTORS[:-1]}, "ptp": "mean", "region": "first"})
        vals.append(np.mean([max(r2(p, a[f]) for f in FACTORS) for p in (rng.permutation(a.ptp) for _ in range(n//10))]))
    return float(np.mean(vals))


if __name__ == "__main__":
    sales, market = load()
    r = backtest(sales, market)
    dev, test = r[r.period <= SPLIT], r[r.period > SPLIT]
    fd, ft, fa = fairness(dev), fairness(test), fairness(r)
    pick = choose(fd)
    cols = ["wmape", "in_band", "below_80", "disruption", "max_r2"] + [f"avg_r2_{f}" for f in FACTORS]
    avg = lambda f: f.groupby("method", sort=False)[cols].mean()
    table = avg(ft); table["boom_bust_all"] = fa.groupby("method").boom_bust.mean()
    table["brands_pass"] = ft.assign(p=ft.max_r2 < .3).groupby("method").p.sum()
    chosen = pd.concat([ft[(ft.brand == b) & (ft.method == m)] for b, m in pick.items()])
    # Floor/cap: limit how far a territory's target may move from the historical one
    fc = []
    for lim in (None, .05, .10, .15, .20, .30):
        x = backtest(sales, market, ["Regression"], None if lim is None else -lim, lim)
        f = fairness(x[x.period > SPLIT])
        fc.append({"limit": "none" if lim is None else f"+/-{lim:.0%}", **f[cols].mean().to_dict(), "brands_pass": int((f.max_r2 < .3).sum())})
    fc = pd.DataFrame(fc)
    boot = {m: bootstrap(test, m) for m in METHODS if m != "Historical"}
    fd.to_csv(OUT/"fairness_dev.csv", index=False); ft.to_csv(OUT/"fairness_test.csv", index=False)
    table.to_csv(OUT/"method_summary_test.csv"); avg(fd).to_csv(OUT/"method_summary_dev.csv"); fc.to_csv(OUT/"floor_cap_test.csv", index=False)
    test.drop(columns=["hist_goal"]).round(4).to_csv(OUT/"territory_ptp_test.csv", index=False)
    s = {"rx_total": sum(float(v.to_numpy().sum()) for v in sales.values()), "territories": len(REGION), "brands": len(FOCUS),
         "target_rows_test": int((test.method == "Historical").sum()), "target_rows_all": int((r.method == "Historical").sum()),
         "dev": [str(dev.period.min()), str(dev.period.max())], "test": [str(test.period.min()), str(test.period.max())],
         "picked": pick, "picked_test": chosen[cols].mean().to_dict(), "picked_pass": int((chosen.max_r2 < .3).sum()),
         "noise_max_r2": noise_level(test), "bootstrap_vs_historical": boot}
    json.dump(s, open(OUT/"summary.json", "w"), indent=1, default=float)
    print(json.dumps(s, indent=1, default=float)); print(avg(fd).round(3).T.to_string()); print(table.round(3).T.to_string()); print(fc.round(3).T.to_string())
