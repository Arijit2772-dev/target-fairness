import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np, pandas as pd, pytest
from engine import *

rng = np.random.default_rng(0)
S = rng.gamma(5, 200, (51, 21)); M = S * rng.uniform(2, 6, (51, 1))

@pytest.mark.parametrize("m", METHODS)
def test_shares_sum_to_one_and_are_positive(m):
    s = shares(S, M, 14, m)
    assert abs(s.sum() - 1) < 1e-9 and (s >= 0).all()

@pytest.mark.parametrize("m", METHODS)
def test_no_look_ahead(m):
    S2, M2 = S.copy(), M.copy(); S2[:, 15:] *= 50; M2[:, 15:] *= 9
    assert np.allclose(shares(S, M, 14, m), shares(S2, M2, 14, m))

def test_fair_share_ignores_own_sales():
    S2 = S.copy(); S2[0] *= 3
    assert np.allclose(shares(S, M, 14, "Fair share"), shares(S2, M, 14, "Fair share"))

def test_floor_cap_keeps_sum_and_limits():
    base = _b = rng.gamma(2, 1, 51); goal = base * rng.uniform(.3, 2.5, 51)
    g = floor_cap(goal, base, -.1, .1); ref = base/base.sum()*goal.sum()
    assert abs(g.sum()-goal.sum()) < 1e-6*goal.sum()
    assert (g >= ref*.9-1e-9).all() and (g <= ref*1.1+1e-9).all()

def test_r2_finds_planted_bias_and_not_noise():
    x = pd.Series(rng.normal(size=400))
    assert r2(1 + .1*x, x) > .99 and r2(rng.normal(size=400), x) < .05

def test_targets_add_up_to_national_goal():
    sales, market = load(); b = "JARDIANCE"
    j = 14
    assert abs((shares(sales[b].to_numpy(), market[b].to_numpy(), j, "Regression")).sum() - 1) < 1e-9
