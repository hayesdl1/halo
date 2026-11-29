"""Tables for the final paper (M8): regimes, summary statistics, correlations, and the
exploratory obsolescence test (spec 4.4).

Everything here is pre-holdout (holding months before ``holdout.start``). The holdout
numbers in the paper are read from results/holdout_*.csv, which M7 wrote once.

Regime rules (fixed before looking at the results):

- Named episodes use calendar dates: the dot-com run-up (1998-01 to 2000-03, to the
  NASDAQ peak), the dot-com bust (2000-04 to 2002-09, to the NASDAQ trough), the
  financial crisis (2007-11 to 2009-02, S&P 500 peak to trough), the COVID crash
  (2020-02 to 2020-03), the post-COVID recovery (2020-04 to 2021-12) and the 2022 rate
  and inflation shock (2022-01 to 2022-12).
- Value vs growth: months when the trailing 12-month HML return, known at the start of
  the month, is positive vs negative. The same split on the current month's HML is also
  reported; that one is descriptive only, since it uses the month's own factor return.
- Inflation: year-over-year CPI-U (FRED CPIAUCSL) as of the previous month, above 3%
  vs at or below 3%.
- Rates: the 10-year Treasury yield rose vs fell over the month (as in M6).

Obsolescence metrics (higher means more obsolescence risk, entered with a negative sign,
so a high rank means LOW obsolescence): depreciation rate dp / ppegt, R&D intensity
xrd / sale (missing xrd treated as 0, as is standard), intangible share intan / at
(missing intan treated as 0, as in the main score). These are tested once with equal
weights. Nothing is tuned, so no new tuning trials are added.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from halo import METRICS
from halo.evaluate import perf_stats, regress, window
from halo.portfolio import long_short
from halo.score import pct_ranks

CPI_FILE = "fred_cpi.parquet"
OBS_METRICS = ("dep", "rnd", "ias")
FF6 = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]

EPISODES = [
    ("Dot-com run-up", "1998-01", "2000-03"),
    ("Dot-com bust", "2000-04", "2002-09"),
    ("Financial crisis", "2007-11", "2009-02"),
    ("COVID crash", "2020-02", "2020-03"),
    ("Post-COVID recovery", "2020-04", "2021-12"),
    ("2022 rate and inflation shock", "2022-01", "2022-12"),
]


# ---- data -------------------------------------------------------------------------------

def pull_cpi(out_dir, fetch=None) -> pd.DataFrame:
    """CPI-U index level (FRED CPIAUCSL) and its year-over-year change, keyed by month."""
    from halo.factors import FRED_URL, _fetch_url
    fetch = fetch or _fetch_url
    df = pd.read_csv(io.StringIO(fetch(FRED_URL.format(series="CPIAUCSL"))))
    out = pd.DataFrame({"month": pd.to_datetime(df.iloc[:, 0]).dt.to_period("M"),
                        "cpi": pd.to_numeric(df.iloc[:, 1], errors="coerce")})
    out = out.sort_values("month").reset_index(drop=True)
    out["cpi_yoy"] = out["cpi"] / out["cpi"].shift(12) - 1
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out.to_parquet(Path(out_dir) / CPI_FILE, index=False)
    return out


# ---- regimes ----------------------------------------------------------------------------

def regime_masks(index: pd.PeriodIndex, F: pd.DataFrame,
                 cpi: pd.DataFrame | None) -> list[tuple[str, str, pd.Series]]:
    """(group, label, boolean mask over ``index``) for every regime in the module doc."""
    out = []
    for label, a, b in EPISODES:
        out.append(("Episode", f"{label} ({a} to {b})",
                    pd.Series((index >= pd.Period(a, "M")) & (index <= pd.Period(b, "M")),
                              index=index)))
    hml = F["hml"]
    trail = np.log1p(hml).rolling(12).sum().shift(1)       # known at the start of month t
    t = trail.reindex(index)
    out.append(("Value vs growth", "Value leading (trailing 12m HML > 0)", t > 0))
    out.append(("Value vs growth", "Growth leading (trailing 12m HML < 0)", t < 0))
    h = hml.reindex(index)
    out.append(("Value vs growth", "Value month (same-month HML > 0)", h > 0))
    out.append(("Value vs growth", "Growth month (same-month HML < 0)", h < 0))
    if cpi is not None:
        infl = cpi.set_index("month")["cpi_yoy"].shift(1).reindex(index)
        out.append(("Inflation", "CPI inflation above 3%", infl > 0.03))
        out.append(("Inflation", "CPI inflation 3% or below", infl <= 0.03))
    if "gs10" in F:
        d = F["gs10"].diff().reindex(index)
        out.append(("Rates", "10-year yield rose", d > 0))
        out.append(("Rates", "10-year yield fell", d < 0))
    return [(g, lab, m.fillna(False).astype(bool)) for g, lab, m in out]


def regime_table(series: dict[str, pd.Series], F: pd.DataFrame, cpi: pd.DataFrame | None,
                 lags: int = 6) -> pd.DataFrame:
    """Mean, volatility and Newey-West t of each series within each regime. The market
    excess return over the same months is shown for context."""
    rows = []
    for name, s in series.items():
        s = s.dropna()
        for group, label, m in regime_masks(s.index, F, cpi):
            w = s[m.to_numpy()]
            if len(w) < 2:
                continue
            st = perf_stats(w, lags=lags)
            mkt = F["mktrf"].reindex(w.index)
            rows.append({"strategy": name, "group": group, "regime": label,
                         "months": st["months"], "mean_ann": st["mean_ann"],
                         "vol_ann": st["vol_ann"], "t_nw": st["t_nw"],
                         "cum_return": float((1 + w).prod() - 1),
                         "mkt_excess_mean_ann": float(12 * mkt.mean())})
    return pd.DataFrame(rows)


# ---- summary statistics and correlations -------------------------------------------------

def summary_table(series: dict[str, tuple[pd.Series, bool]], rf: pd.Series,
                  lags: int = 6) -> pd.DataFrame:
    """Average annual return, risk premium, standard deviation and Sharpe.

    ``series`` maps a name to (monthly returns, is_long_only). For long-only portfolios
    the risk premium is the return minus the T-bill rate. For long-short portfolios the
    return is already a zero-cost spread, so the premium is the return itself.
    """
    rows = []
    for name, (r, long_only) in series.items():
        r = r.dropna()
        ex = r - rf.reindex(r.index) if long_only else r
        st = perf_stats(r, lags=lags)
        sd = ex.std()
        rows.append({"portfolio": name, "start": str(r.index.min()), "end": str(r.index.max()),
                     "months": len(r), "mean_ann": st["mean_ann"],
                     "premium_ann": float(12 * ex.mean()), "sd_ann": st["vol_ann"],
                     "sharpe": float(ex.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan,
                     "t_premium_nw": perf_stats(ex, lags=lags)["t_nw"],
                     "max_drawdown": st["max_drawdown"], "hit_rate": st["hit_rate"]})
    return pd.DataFrame(rows)


def correlation_matrix(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Pearson correlations of monthly returns over the months all series share."""
    d = pd.concat(series, axis=1, join="inner").dropna()
    c = d.corr()
    c.index.name = f"months={len(d)}"
    return c


# ---- obsolescence extension ----------------------------------------------------------------

def obsolescence_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    """Percentile ranks of LOW obsolescence for the three spec 4.4 metrics, within the
    eligible universe each month, plus the low-obsolescence and nine-metric HALO scores.

    Nine-metric score: equal-weight mean of the six capital intensity ranks and the
    available low-obsolescence ranks, for stocks that have the main score that month.
    """
    p = panel
    ppegt = p["ppegt"].where(p["ppegt"] > 0)
    sale = p["sale"].where(p["sale"] > 0)
    at = p["at"].where(p["at"] > 0)
    raw = pd.DataFrame({
        "dep": p["dp"] / ppegt,
        "rnd": p["xrd"].fillna(0) / sale,
        "ias": p["intan"].fillna(0) / at,
    }, index=p.index).replace([np.inf, -np.inf], np.nan)
    raw[~p["eligible"].to_numpy()] = np.nan
    low = pct_ranks(-raw, p["month"])                    # high rank = low obsolescence
    out = low.add_prefix("pct_low_")
    n_obs = low.notna().sum(axis=1)
    out["score_lowobs"] = low.mean(axis=1).where(n_obs >= 2)
    heavy = p[[f"pct_{m}" for m in METRICS]]
    allr = pd.concat([heavy.set_axis(list(METRICS), axis=1), low], axis=1)
    out["score_halo9"] = allr.mean(axis=1).where(p["score"].notna())
    return out


def obsolescence_tests(panel: pd.DataFrame, cfg: dict, F: pd.DataFrame,
                       windows: list[tuple[str, str, str]], lags: int = 6) -> tuple:
    """Long-short (Q5 minus Q1, net) for each low-obsolescence rank, the low-obsolescence
    composite, the nine-metric HALO score and, for comparison, the six-metric score.
    Returns the summary table and the monthly net series."""
    ranks = obsolescence_ranks(panel)
    p = pd.concat([panel, ranks], axis=1)
    cols = {"six-metric score (Goldman)": "score",
            "nine-metric HALO score": "score_halo9",
            "low obsolescence composite": "score_lowobs",
            "low depreciation rate (dp/ppegt)": "pct_low_dep",
            "low R&D intensity (xrd/sale)": "pct_low_rnd",
            "low intangible share (intan/at)": "pct_low_ias"}
    series, rows = {}, []
    for name, col in cols.items():
        ls = long_short(p, cfg, score_col=col).set_index("hold_month")
        series[name] = ls["ls_net"]
        for wname, a, b in windows:
            w = window(ls["ls_net"], a, b)
            st = perf_stats(w, lags=lags)
            al = regress(w, F, FF6, lags)
            rows.append({"strategy": name, "window": wname, "months": st["months"],
                         "mean_ann": st["mean_ann"], "vol_ann": st["vol_ann"],
                         "sharpe": st["sharpe"], "t_nw": st["t_nw"],
                         "alpha_ff5umd_ann": al.get("alpha_ann"),
                         "alpha_ff5umd_t": al.get("alpha_t"),
                         "b_hml": al.get("b_hml"), "b_cma": al.get("b_cma")})
    corr = pd.concat({k: ranks[c] if c in ranks else panel[c] for k, c in
                      [("six-metric", "score"), ("low obsolescence", "score_lowobs")]},
                     axis=1)
    cs = corr[panel["eligible"].to_numpy()].groupby(panel.loc[panel["eligible"], "month"]).corr(
        method="spearman")
    rank_corr = float(cs.xs("six-metric", level=1)["low obsolescence"].mean())
    return pd.DataFrame(rows), series, rank_corr
