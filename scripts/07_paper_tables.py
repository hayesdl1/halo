"""M8: extra tables for the final paper, all on pre-holdout months.

    python scripts/07_paper_tables.py

Run after scripts/05_evaluate.py. Reads data/processed/panel.parquet, data/raw/ (factors,
rates) and results/oos_returns.csv. Downloads CPI from FRED once (public data, cached in
data/raw/fred_cpi.parquet); --skip-cpi drops the inflation regime. Writes:

    results/paper_summary.csv        average return, risk premium, std dev, Sharpe
    results/paper_correlations.csv   monthly correlation matrix
    results/paper_regimes.csv        returns by named episode, value/growth, inflation, rates
    results/paper_obsolescence.csv   exploratory obsolescence test (spec 4.4), not tuned

Never reads a holdout month. Expect 2 to 5 minutes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from halo import METRICS, REPO_ROOT
from halo.config import load_config
from halo.evaluate import factor_frame, window
from halo.factors import load_factors, load_rates
from halo.paper import (
    CPI_FILE,
    correlation_matrix,
    obsolescence_tests,
    pull_cpi,
    regime_table,
    summary_table,
)
from halo.portfolio import long_short

COLS = ["month", "permno", "eligible", "score", "ret_next", "has_next_row", "mthcap",
        *[f"pct_{m}" for m in METRICS], "dp", "ppegt", "xrd", "sale", "intan", "at"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--panel", type=Path,
                        default=REPO_ROOT / "data" / "processed" / "panel.parquet")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--skip-cpi", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    cfg = load_config()
    lags = cfg["evaluation"]["newey_west_lags"]
    holdout = pd.Period(cfg["holdout"]["start"], "M")
    start, last = cfg["sample"]["return_start"], str(holdout - 1)
    res = args.results

    panel = pd.read_parquet(args.panel, columns=COLS)
    panel = panel[panel["month"] + 1 < holdout].reset_index(drop=True)
    assert (panel["month"] + 1).max() < holdout, "holdout month in the panel"
    F = factor_frame(load_factors(args.raw_dir), load_rates(args.raw_dir))
    cpi = None
    if not args.skip_cpi:
        path = args.raw_dir / CPI_FILE
        cpi = pd.read_parquet(path) if path.exists() else pull_cpi(args.raw_dir)

    oos = pd.read_csv(res / "oos_returns.csv")
    oos["hold_month"] = pd.PeriodIndex(oos["hold_month"], freq="M")
    oos = oos.set_index("hold_month")
    assert oos.index.max() < holdout

    print("Equal-weight replica:")
    rep = long_short(panel, cfg).set_index("hold_month")
    diff = (rep["ls_net"].reindex(oos.index) - oos["replica_eq_net"]).abs().max()
    assert diff < 1e-9, f"panel does not match results/oos_returns.csv ({diff})"
    rep = window(rep, start, last)
    tuned = oos["tuned_l1_net"]
    mkt = (F["mktrf"] + F["rf"]).rename("market")

    print("Summary table:")
    names = {1: "Q1 (capital light)", 2: "Q2", 3: "Q3", 4: "Q4", 5: "Q5 (capital intensive)"}
    series = {names[i]: (rep[f"q{i}"], True) for i in range(1, 6)}
    series.update({
        "Q5 minus Q1, gross": (rep["ls_gross"], False),
        "Q5 minus Q1, net": (rep["ls_net"], False),
        "Tuned blend Q5 minus Q1, net (2008-2022)": (tuned, False),
        "Market (CRSP value weight)": (window(mkt, start, last), True),
        "HML (value minus growth)": (window(F["hml"], start, last), False),
        "CMA (conservative minus aggressive)": (window(F["cma"], start, last), False),
    })
    summary_table(series, F["rf"], lags).to_csv(res / "paper_summary.csv", index=False)

    print("Obsolescence extension (exploratory):")
    oos_a, oos_b = str(oos.index.min()), str(oos.index.max())
    obs, obs_series, rank_corr = obsolescence_tests(
        panel, cfg, F, [(f"full {start} to {last}", start, last),
                        (f"oos {oos_a} to {oos_b}", oos_a, oos_b)], lags)
    obs["rank_corr_with_six_metric_score"] = rank_corr
    obs.to_csv(res / "paper_obsolescence.csv", index=False)

    print("Correlations:")
    corr = correlation_matrix({
        "HALO Q5-Q1 net": rep["ls_net"],
        "Low obsolescence Q5-Q1 net": window(obs_series["low obsolescence composite"],
                                             start, last),
        "MKT-RF": F["mktrf"], "SMB": F["smb"], "HML": F["hml"], "RMW": F["rmw"],
        "CMA": F["cma"], "UMD": F["umd"], "dTerm": F["d_term"], "dDefault": F["d_def"]})
    corr.to_csv(res / "paper_correlations.csv")

    print("Regimes:")
    reg = regime_table({"replica_eq": rep["ls_net"], "tuned_l1": tuned}, F, cpi, lags)
    reg.to_csv(res / "paper_regimes.csv", index=False)

    print("\n" + "=" * 25 + " PASTE EVERYTHING BELOW THIS LINE " + "=" * 25)
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.3f}".format):
        for f in ["paper_summary", "paper_correlations", "paper_regimes",
                  "paper_obsolescence"]:
            print(f"\n## {f}.csv\n{pd.read_csv(res / f'{f}.csv').to_string(index=False)}")
    print(f"\nFinished in {time.time() - t0:.0f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
