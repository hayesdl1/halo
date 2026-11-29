"""M8: paper tables (regimes, summary, correlations, obsolescence ranks) on synthetic data."""

import numpy as np
import pandas as pd

from halo import METRICS
from halo.paper import (
    correlation_matrix,
    obsolescence_ranks,
    pull_cpi,
    regime_masks,
    regime_table,
    summary_table,
)


def _factors(n=60, start="1997-01", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range(start, periods=n, freq="M")
    return pd.DataFrame({"mktrf": rng.normal(0.005, 0.04, n), "hml": rng.normal(0, 0.03, n),
                         "rf": np.full(n, 0.002), "gs10": 0.05 + rng.normal(0, 0.002, n)
                         .cumsum()}, index=idx)


def test_episode_masks_cover_their_dates():
    F = _factors()
    masks = {lab: m for _, lab, m in regime_masks(F.index, F, None)}
    run_up = masks["Dot-com run-up (1998-01 to 2000-03)"]
    assert run_up.sum() == 27
    assert run_up[pd.Period("1998-01", "M")] and not run_up[pd.Period("2000-04", "M")]


def test_trailing_hml_regime_uses_only_past_months():
    F = _factors()
    masks = {lab: m for _, lab, m in regime_masks(F.index, F, None)}
    lead = masks["Value leading (trailing 12m HML > 0)"]
    # Changing this month's HML must not change this month's trailing regime.
    F2 = F.copy()
    F2.iloc[30, F2.columns.get_loc("hml")] = 0.5
    lead2 = {lab: m for _, lab, m in regime_masks(F2.index, F2, None)}[
        "Value leading (trailing 12m HML > 0)"]
    assert lead.iloc[30] == lead2.iloc[30]
    assert not lead.iloc[:12].any()              # no full trailing year yet


def test_inflation_regime_is_lagged_one_month():
    F = _factors()
    cpi = pd.DataFrame({"month": F.index, "cpi_yoy": np.where(np.arange(len(F)) == 20, 0.05,
                                                               0.01)})
    masks = {lab: m for _, lab, m in regime_masks(F.index, F, cpi)}
    hi = masks["CPI inflation above 3%"]
    assert hi.sum() == 1 and hi.iloc[21]


def test_pull_cpi_parses_fred(tmp_path):
    text = "observation_date,CPIAUCSL\n" + "\n".join(
        f"{d:%Y-%m-%d},{100 * 1.01 ** i:.4f}" for i, d in
        enumerate(pd.date_range("2000-01-01", periods=24, freq="MS")))
    out = pull_cpi(tmp_path, fetch=lambda url: text)
    assert (tmp_path / "fred_cpi.parquet").exists()
    assert abs(out["cpi_yoy"].iloc[-1] - (1.01 ** 12 - 1)) < 1e-4


def test_summary_premium_subtracts_rf_for_long_only():
    F = _factors()
    r = pd.Series(0.01, index=F.index)
    s = summary_table({"long": (r, True), "spread": (r, False)}, F["rf"], lags=0)
    s = s.set_index("portfolio")
    assert abs(s.loc["long", "premium_ann"] - 12 * 0.008) < 1e-12
    assert abs(s.loc["spread", "premium_ann"] - 0.12) < 1e-12


def test_regime_table_and_correlations_run():
    F = _factors()
    s = F["mktrf"] * 0.5 + 0.001
    reg = regime_table({"x": s}, F, None, lags=2)
    assert {"Episode", "Value vs growth", "Rates"} <= set(reg["group"])
    c = correlation_matrix({"x": s, "mkt": F["mktrf"]})
    assert abs(c.loc["x", "mkt"] - 1) < 1e-12


def test_obsolescence_ranks_direction_and_nine_metric_score():
    n = 5
    p = pd.DataFrame({
        "month": pd.Period("2000-01", "M"), "permno": range(n), "eligible": True,
        "dp": [1.0, 2, 3, 4, 5], "ppegt": 10.0, "xrd": [np.nan, 1, 2, 3, 4],
        "sale": 10.0, "intan": [0.0, 1, 2, 3, np.nan], "at": 10.0, "score": 0.5,
        **{f"pct_{m}": 0.5 for m in METRICS}})
    r = obsolescence_ranks(p)
    # Lowest depreciation rate (stock 0) gets the highest low-obsolescence rank.
    assert r["pct_low_dep"].idxmax() == 0 and r["pct_low_dep"].idxmin() == 4
    # Missing xrd counts as zero R&D; missing intan counts as zero intangibles.
    assert r.loc[0, "pct_low_rnd"] == 1.0
    assert r.loc[4, "pct_low_ias"] == r.loc[0, "pct_low_ias"]
    expected = (6 * 0.5 + r.loc[0, ["pct_low_dep", "pct_low_rnd", "pct_low_ias"]].sum()) / 9
    assert abs(r.loc[0, "score_halo9"] - expected) < 1e-12
