"""Target-setting engine: build the territory model, set targets, test fairness.

Every method splits the SAME national goal between territories, so differences in the
results come from the split and not from the quality of the national forecast.
Targets for quarter t use data up to quarter t-2 only (one quarter of reporting lag).
"""
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parents[1]
FOCUS = {"JARDIANCE": "SGLT2", "FARXIGA": "SGLT2", "OZEMPIC": "GLP1", "TRULICITY": "GLP1",
         "SYMBICORT": "Inhalers", "TRELEGY": "Inhalers", "ELIQUIS": "Anticoagulants",
         "XARELTO": "Anticoagulants", "VRAYLAR": "Antipsychotics", "REXULTI": "Antipsychotics"}
TEAM = {"SGLT2": "Diabetes", "GLP1": "Diabetes", "Inhalers": "Respiratory",
        "Anticoagulants": "Cardiology", "Antipsychotics": "CNS"}
REGION = {s: r for r, ss in {
    "Northeast": "CT ME MA NH RI VT NJ NY PA", "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA"}.items() for s in ss.split()}
METHODS = ["Historical", "Fair share", "Fair share + market share", "Fair share + KPIs", "Trend", "Regression"]
LAG = 2
MIN_RX = 400   # territories below this over four quarters are too small for a separate target test


def load(path=ROOT / "data" / "sdud_state_brand_quarter.csv", last="2026Q1"):
    """Return (sales, market): dicts of Territory x Quarter tables, keyed by focus brand."""
    d = pd.read_csv(path)
    d = d[d.state.isin(REGION)]                      # drops national total (XX) and Puerto Rico
    d["period"] = pd.PeriodIndex(d.year.astype(str) + "Q" + d.quarter.astype(str), freq="Q")
    d = d[d.period <= pd.Period(last, "Q")]
    d["rx"] = d.rx.fillna(0)
    wide = lambda x: x.pivot_table(index="state", columns="period", values="rx", aggfunc="sum").reindex(sorted(REGION)).fillna(0.0)
    sales = {b: wide(d[d.brand == b]) for b in FOCUS}
    market = {b: wide(d[d.market == m]) for b, m in FOCUS.items()}
    return sales, market


def _norm(x):
    x = np.clip(np.nan_to_num(np.asarray(x, float)), 0, None)
    return x / x.sum()


def _features(S, M, j):
    """Territory features known at column j (last four quarters vs the four before)."""
    s1, s0 = S[:, j-3:j+1].sum(1) + 1, S[:, j-7:j-3].sum(1) + 1
    m1, m0 = M[:, j-3:j+1].sum(1) + 1, M[:, j-7:j-3].sum(1) + 1
    sq, mq = S[:, j] + 1, M[:, j] + 1
    f = np.column_stack([np.log(s1/s0), np.log(m1/m0), np.log(s1/m1), np.log(sq/(s1/4)), np.log(mq/(m1/4))])
    return f - f.mean(0), s1


def shares(S, M, j, method, w=0.5):
    """Share of the national goal for each territory, from data up to column j."""
    s4, m4 = S[:, j-3:j+1].sum(1), M[:, j-3:j+1].sum(1)
    hist, fair = _norm(s4), _norm(m4)
    if method == "Historical":
        return hist
    if method == "Fair share":
        return fair
    if method == "Fair share + market share":
        return _norm((1-w)*hist + w*fair)
    if method == "Fair share + KPIs":               # latest market volume x latest own share, pulled 10% to national share
        ms = (S[:, j-1:j+1].sum(1) + 1) / (M[:, j-1:j+1].sum(1) + 1)
        nat = S[:, j-1:j+1].sum() / M[:, j-1:j+1].sum()
        return _norm(M[:, j-1:j+1].sum(1) * (0.9*ms + 0.1*nat))
    if method == "Trend":                           # straight line through six quarters, damped by half
        x = np.arange(6) - 2.5
        Y = S[:, j-5:j+1]
        slope = Y @ x / (x @ x)
        return _norm(Y.mean(1) + slope * (2.5 + 0.5*LAG))
    if method == "Regression":                      # ridge on relative growth, walk-forward
        X, y = [], []
        for k in range(7, j-LAG+1):
            f, s1 = _features(S, M, k)
            t = np.log((S[:, k+LAG] + 1) / (s1/4))
            X.append(f); y.append(t - t.mean())
        f, s1 = _features(S, M, j)
        if len(X) < 2:
            return hist
        X, y = np.vstack(X), np.concatenate(y)
        y = np.clip(y, *np.quantile(y, [.02, .98]))
        sd = X.std(0) + 1e-9
        beta = np.linalg.solve((X/sd).T @ (X/sd) + 10*np.eye(X.shape[1]), (X/sd).T @ y)
        return _norm(s1 * np.exp((f/sd) @ beta))
    raise ValueError(method)


def floor_cap(goal, base, floor=-0.10, cap=0.10):
    """Keep each territory within [floor, cap] of a proportional goal, and keep the national sum."""
    goal, base = np.asarray(goal, float), np.asarray(base, float)
    ref = base / base.sum() * goal.sum()
    lo, hi = ref*(1+floor), ref*(1+cap)
    a, b = 0.0, 1e6                                  # find the scale k so clip(k*goal) sums to the goal
    if (goal <= 0).any():
        goal = np.maximum(goal, 1e-9)
    for _ in range(200):
        k = (a+b)/2
        if np.clip(k*goal, lo, hi).sum() < goal.sum(): a = k
        else: b = k
    return np.clip(b*goal, lo, hi)


def backtest(sales, market, methods=METHODS, floor=None, cap=None):
    """One row per brand, method, quarter and territory, with target, actual and PTP."""
    out = []
    for b in sales:
        S, M = sales[b].to_numpy(), market[b].to_numpy()
        for t in range(7+LAG, S.shape[1]):
            j = t - LAG
            hist = shares(S, M, j, "Historical")
            s4, s0 = S[:, j-3:j+1].sum(1), S[:, j-7:j-3].sum(1)
            m4, m0 = M[:, j-3:j+1].sum(1), M[:, j-7:j-3].sum(1)
            for m in methods:
                goal = shares(S, M, j, m) * S[:, t].sum()
                if floor is not None:
                    goal = floor_cap(goal, hist, floor, cap)
                out.append(pd.DataFrame({
                    "brand": b, "team": TEAM[FOCUS[b]], "method": m, "period": sales[b].columns[t],
                    "territory": sales[b].index, "target": goal, "actual": S[:, t], "hist_goal": hist*S[:, t].sum(),
                    "size": np.log(s4+1), "growth": np.log((s4+1)/(s0+1)), "mkt_share": s4/(m4+1),
                    "mkt_size": np.log(m4+1), "mkt_growth": np.log((m4+1)/(m0+1))}))
    r = pd.concat(out, ignore_index=True)
    r["region"] = r.territory.map(REGION)
    r = r[r["size"] >= np.log(MIN_RX + 1)].reset_index(drop=True)
    r["ptp"] = r.actual / r.target
    return r


FACTORS = ["size", "growth", "mkt_share", "mkt_size", "mkt_growth", "region"]


def r2(y, x):
    """R-squared of PTP on one factor. Text factors are treated as groups."""
    y = np.asarray(y, float)
    if not pd.api.types.is_numeric_dtype(x):
        g = pd.Series(y).groupby(np.asarray(x)).transform("mean")
        return float(((g - y.mean())**2).sum() / ((y - y.mean())**2).sum())
    return float(np.corrcoef(y, np.asarray(x, float))[0, 1]**2)


def fairness(r):
    """Fairness and accuracy per brand x method, averaged over quarters."""
    rows = []
    for (b, m), g in r.groupby(["brand", "method"], sort=False):
        per = []
        for _, q in g.groupby("period"):
            y = q.ptp.clip(0, 3)
            d = {f"r2_{f}": r2(y, q[f]) for f in FACTORS}
            d["wmape"] = (q.target-q.actual).abs().sum() / q.actual.sum()
            d["in_band"] = q.ptp.between(.9, 1.1).mean()
            d["below_80"] = (q.ptp < .8).mean()
            d["disruption"] = (q.target-q.hist_goal).abs().sum() / 2 / q.target.sum()
            per.append(d)
        row = pd.DataFrame(per).mean().to_dict()
        # Bias test on each territory's average PTP: does the same kind of territory always win?
        a = g.assign(ptp=g.ptp.clip(0, 3)).groupby("territory").agg(
            {**{f: "mean" for f in FACTORS[:-1]}, "ptp": "mean", "region": "first"})
        row.update({f"avg_r2_{f}": r2(a.ptp, a[f]) for f in FACTORS})
        row["max_r2"] = max(row[f"avg_r2_{f}"] for f in FACTORS)
        # Boom-bust: top-quarter territories that land in the bottom quarter four quarters later
        P = g.pivot(index="period", columns="territory", values="ptp").rank(axis=1, pct=True).to_numpy()
        top, later = P[:-4] > .75, P[4:] <= .25
        row["boom_bust"] = (top & later).sum() / top.sum() if len(P) > 4 else np.nan
        rows.append({"brand": b, "method": m, **row})
    return pd.DataFrame(rows)
