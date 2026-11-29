"""M8: build the final paper as a Word file from the CSVs in results/.

    pip install -e ".[paper]"
    python scripts/08_build_paper.py

Run after scripts/05_evaluate.py, 06_holdout.py and 07_paper_tables.py. Every number in
the paper is read from a CSV in results/ at build time; none is typed into the text.
Writes results/paper/HALO_paper.docx (results/ is gitignored, so the paper is never
committed with derived data in it). Figure 1 is results/charts/quintile_growth.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from halo import REPO_ROOT

FONT = "Times New Roman"


# ---- number formatting ---------------------------------------------------------------------

def pct(x, d=1, sign=False):
    s = f"{100 * x:+.{d}f}%" if sign else f"{100 * x:.{d}f}%"
    return s.replace("-", "−")                        # true minus sign


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")


# ---- results -------------------------------------------------------------------------------

class Results:
    def __init__(self, res: Path):
        r = lambda n: pd.read_csv(res / f"{n}.csv")      # noqa: E731
        self.res = res
        self.summary = r("paper_summary").set_index("portfolio")
        self.corr = pd.read_csv(res / "paper_correlations.csv", index_col=0)
        self.reg = r("paper_regimes")
        self.obs = r("paper_obsolescence")
        self.fr = r("factor_regressions")
        self.hfr = r("holdout_factor_regressions")
        self.hp = r("holdout_perf")
        self.hg = r("holdout_goldman").set_index("strategy")
        self.perf = r("perf_summary")
        self.comp = r("comparisons").set_index("comparison")["value"]
        self.rc = r("reality_check").iloc[0]
        self.fm = r("fama_macbeth")
        self.span = r("spanning").set_index("strategy")
        self.rob = r("robustness")
        self.hw = r("holdout_weights")
        self.checks = r("data_checks")
        self.sub = r("subperiods")
        c = r("composition")
        c = c[c["group"] == "ff12"]
        self.ind = (c.groupby(["basket", "industry"])["share"].sum()
                    / c.groupby("basket")["year"].nunique())

    def f(self, strategy, model, window="full"):
        name = {"full": "replica_eq (full)", "oos": "replica_eq (oos)", "tuned": "tuned_l1"}
        d = self.fr[(self.fr["strategy"] == name[window]) & (self.fr["model"] == model)
                    & (self.fr["returns"] == "net")]
        return d.iloc[0]

    def hold(self, strategy, window="holdout"):
        d = self.hp[(self.hp["strategy"] == strategy) & (self.hp["returns"] == "net")
                    & self.hp["window"].str.startswith(window)]
        return d.iloc[0]

    def oos(self, strategy):
        d = self.perf[(self.perf["strategy"] == strategy) & (self.perf["returns"] == "net")
                      & self.perf["window"].str.startswith("oos")]
        return d.iloc[0]

    def regime(self, strategy, label_start):
        d = self.reg[(self.reg["strategy"] == strategy)
                     & self.reg["regime"].str.startswith(label_start)]
        return d.iloc[0]

    def ob(self, strategy, window="full"):
        d = self.obs[(self.obs["strategy"] == strategy) & self.obs["window"].str.startswith(window)]
        return d.iloc[0]


# ---- document helpers ------------------------------------------------------------------------

def setup(doc: Document):
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE
    pf.space_before, pf.space_after = Pt(0), Pt(0)
    # Page numbers in the footer.
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def para(doc, text, indent=True, align=None, italic=False, bold=False, size=None,
         single=False, keep_next=False):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.5)
    if align:
        p.alignment = align
    if single:
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.keep_with_next = keep_next
    r = p.add_run(text)
    r.italic, r.bold = italic, bold
    if size:
        r.font.size = Pt(size)
    return p


def heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    return p


def equation(doc, parts):
    """Centered equation. ``parts`` is a list of strings; text after "_" up to the next
    space is set as a subscript, so "MKT_t" prints MKT with a subscript t."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for chunk in parts:
        tokens = chunk.split(" ")
        for k, tok in enumerate(tokens):
            base, _, sub = tok.partition("_")
            p.add_run(base)
            if sub:
                p.add_run(sub).font.subscript = True
            if k < len(tokens) - 1:
                p.add_run(" ")
    return p


def figure(doc, path: Path, caption: str, width=6.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    c = para(doc, caption, indent=False, size=10, single=True)
    c.paragraph_format.space_after = Pt(9)


def table(doc, title, header, rows, widths, note=None, size=9, first_align_left=True):
    cap = para(doc, title, indent=False, bold=True, size=10, single=True, keep_next=True)
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, row in enumerate([header, *rows]):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Inches(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            p.paragraph_format.first_line_indent = Inches(0)
            p.paragraph_format.keep_with_next = i < len(rows)    # never split a table
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0 and first_align_left
                           else WD_ALIGN_PARAGRAPH.CENTER)
            r = p.add_run(str(val))
            r.font.size = Pt(size)
            r.bold = i == 0
    _rules(t, len(rows))
    if note:
        n = para(doc, note, indent=False, size=9, single=True)
        n.paragraph_format.space_before = Pt(3)
        n.paragraph_format.space_after = Pt(9)
    return t


def _rules(t, n_rows):
    """Academic style: rules above and below the header and at the bottom only."""
    def border(cell, edge):
        tcPr = cell._tc.get_or_add_tcPr()
        b = tcPr.find(qn("w:tcBorders"))
        if b is None:
            b = OxmlElement("w:tcBorders")
            tcPr.append(b)
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "6")
        e.set(qn("w:color"), "000000")
        b.append(e)
    for c in t.rows[0].cells:
        border(c, "top")
        border(c, "bottom")
    for c in t.rows[n_rows].cells:
        border(c, "bottom")


# ---- the paper ---------------------------------------------------------------------------------

def build(R: Results, out: Path):
    doc = Document()
    setup(doc)
    S = R.summary
    q1, q5 = S.loc["Q1 (capital light)"], S.loc["Q5 (capital intensive)"]
    ls, lsg = S.loc["Q5 minus Q1, net"], S.loc["Q5 minus Q1, gross"]
    mkt = S.loc["Market (CRSP value weight)"]
    capm = R.f("replica_eq", "CAPM")
    ff3 = R.f("replica_eq", "FF3")
    carhart = R.f("replica_eq", "Carhart")
    ff6 = R.f("replica_eq", "FF5+UMD")
    rates = R.f("replica_eq", "FF5+UMD+rates")
    oos_eq, oos_tu = R.oos("replica_eq"), R.oos("tuned_l1")
    h_eq, h_tu = R.hold("replica_eq"), R.hold("tuned_l1")
    g_eq, g_tu = R.hold("replica_eq", "Goldman"), R.hold("tuned_l1", "Goldman")
    gold = R.hg.loc["replica_eq"]
    fm = R.fm[(R.fm["window"] == "full") & (R.fm["spec"] == "score + controls")
              & (R.fm["variable"] == "score")].iloc[0]
    span = R.span.loc["replica_eq (full)"] if "replica_eq (full)" in R.span.index else None
    corr_hml = R.corr.loc["HALO Q5-Q1 net", "HML"]
    corr_cma = R.corr.loc["HALO Q5-Q1 net", "CMA"]
    corr_mkt = R.corr.loc["HALO Q5-Q1 net", "MKT-RF"]
    infl_hi = R.regime("replica_eq", "CPI inflation above")
    infl_lo = R.regime("replica_eq", "CPI inflation 3%")
    shock = R.regime("replica_eq", "2022 rate")
    bust = R.regime("replica_eq", "Dot-com bust")
    runup = R.regime("replica_eq", "Dot-com run-up")
    gfc = R.regime("replica_eq", "Financial crisis")
    covid = R.regime("replica_eq", "Post-COVID recovery")
    crash = R.regime("replica_eq", "COVID crash")
    v_lead = R.regime("replica_eq", "Value leading")
    g_lead = R.regime("replica_eq", "Growth leading")
    v_mo = R.regime("replica_eq", "Value month")
    g_mo = R.regime("replica_eq", "Growth month")
    y_up = R.regime("replica_eq", "10-year yield rose")
    y_dn = R.regime("replica_eq", "10-year yield fell")
    lowobs = R.ob("low obsolescence composite")
    halo9 = R.ob("nine-metric HALO score")
    lowrd = R.ob("low R&D intensity (xrd/sale)")
    rank_corr = R.obs["rank_corr_with_six_metric_score"].iloc[0]
    rob = R.rob[(R.rob["strategy"] == "replica_eq") & R.rob["window"].str.startswith("1996")]
    rob_max, rob_min = rob["mean_ann"].max(), rob["mean_ann"].min()
    n_var = rob["variant"].nunique() - 1
    tw = R.hw[R.hw["lambda"] == 1.0].iloc[0]
    eligible = R.checks[R.checks["year"] >= 1996]["eligible"].median()
    utils, energy = R.ind[("top", "Utils")], R.ind[("top", "Enrgy")]
    buseq = R.ind[("bottom", "BusEq")]
    n_months = int(ls["months"])
    n_total = n_months + int(h_eq["months"])
    dec = R.sub[(R.sub["strategy"] == "replica_eq") & (R.sub["period"] == "2010-2019")].iloc[0]

    # Title block.
    para(doc, "Heavy Assets, Low Obsolescence, and U.S. Stock Returns", indent=False,
         align=WD_ALIGN_PARAGRAPH.CENTER, bold=True)
    para(doc, "By Daniel Hayes", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Econ 321: Investments, Professor Michael Kelly, Lafayette College. "
         "November 2026", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    # 1. Introduction
    heading(doc, "1. Introduction")
    para(doc, (
        "This paper asks whether stocks with heavy, hard-to-replicate physical assets earn "
        "higher returns, and whether that relationship depends on the market regime. The "
        "idea comes from Goldman Sachs, which calls these firms HALO (Heavy Assets, Low "
        "Obsolescence) and argues that they are protected from disruption by AI. Goldman "
        "finds that a basket of capital-intensive European stocks beat a basket of "
        "capital-light stocks by about 35% from January 2025 (Jaisson et al., 2026)."))
    para(doc, (
        "To test this, I rebuild Goldman's Capital Intensity Score for the 1,000 largest U.S. "
        "non-financial stocks from 1996 to 2025, and form a portfolio that buys the most "
        "capital-intensive fifth of stocks and shorts the least capital-intensive fifth. I "
        "then ask four questions. Does this long-short portfolio earn positive returns? Do "
        "those returns survive controls for known risk factors? In which market regimes "
        "does it work? And does a different blend of Goldman's six ratios, or an added "
        "measure of obsolescence, do better than Goldman's equal weights out of sample?"))
    para(doc, (
        f"The short answer is no. Over {n_months} months the spread is around "
        f"{pct(ls['mean_ann'])} a year and not significant, before and after factor controls, "
        "and it also lost money in a 2023 to 2025 holdout period that I only looked at once. "
        "HALO does well in some periods, like 2022 and 2025, but those periods line up with "
        "value rallies and high inflation, and they reverse."))

    # 2. Literature review
    heading(doc, "2. Literature Review")
    para(doc, (
        "Goldman's note (Jaisson, Oppenheimer, Bell, and Ferrannini, 2026) argues that after a "
        "decade in which near-zero interest rates favored capital-light growth stocks, the "
        "post-COVID inflation shock, supply-chain disruption, and AI have shifted market "
        "leadership back to firms with tangible capacity. To make this measurable, Goldman "
        "builds a Capital Intensity Score: each stock is ranked on six ratios of asset "
        "intensity, and the score is the average of those percentile ranks. Goldman links the "
        "2025 gain to higher rates, manufacturing strength, and Value outperforming Growth."))
    para(doc, (
        "The note is a useful definition of HALO, but it is weak evidence that HALO is a "
        "factor. First, it is a sell-side strategy note, not a peer-reviewed study, and it "
        "reports returns over about one year with no standard errors or factor-adjusted "
        "returns. Second, Goldman's own charts show the spread tracking Value versus Growth, "
        "so the gain may simply be a value tilt in a high-rate period. Third, all six ratios "
        "measure how heavy a firm's assets are, and none measures obsolescence. Finally, the "
        "baskets were built in 2026 and judged over a window when they had already done well. "
        "The only academic-style use of the score I found, Kirillov and Myagkov (2026), uses "
        "it as a pairs-trading filter rather than a long-short strategy, and finds no usable "
        "signal."))
    para(doc, (
        "Older academic work points the other way. Titman, Wei, and Xie (2004) find that "
        "firms that sharply increase capital investment earn lower returns afterward, and "
        "Cooper, Gulen, and Schill (2008) find the same for firms that grow their assets "
        "quickly. Fama and French (2015) capture this with the investment factor CMA in their "
        "five-factor model, and Fama and French (1993) define the value factor HML that Goldman "
        "says HALO tracks. Chan, Lakonishok, and Sougiannis (2001) link R&D spending, one "
        "possible measure of obsolescence, to later returns. Together, these studies suggest "
        "that heavy investment is not usually rewarded, so a positive HALO premium would be a "
        "reversal. No study yet tests the HALO score over a long sample, net of trading "
        "costs, and against these factors, which is what this paper does."))

    # 3. Data
    heading(doc, "3. Data")
    para(doc, (
        "The dataset combines four main sources. CRSP, for monthly stock returns, prices, and "
        "market values; CRSP includes delisting returns, so the sample has no survivorship "
        "bias. Compustat, for annual accounting data, linked to CRSP through the "
        "CRSP/Compustat Merged table. WRDS, for the Fama-French factors (MKT-RF, SMB, HML, "
        "RMW, CMA, UMD) and the T-bill rate. And finally, FRED, for Treasury yields, Moody's "
        "corporate bond yields, and CPI. Each month the sample is the 1,000 largest U.S. "
        "common stocks with a price of at least $5, excluding financials (SIC 6000 to 6999). "
        f"The median December sample has {eligible:,.0f} stocks, and the final dataset covers "
        f"{n_total} holding months from February 1996 to December 2025."))
    para(doc, (
        "The key variables are Goldman's six ratios, built from Compustat items: tangible "
        "asset intensity (at − che − intan) / sale, fixed asset intensity "
        "ppent / sale, fixed asset share ppent / at, the capital-labor ratio "
        "(at − che − intan) / emp, capex intensity capx / sale, and capex load "
        "capx / EBITDA, which is left missing when EBITDA is zero or negative. To avoid "
        "look-ahead bias, a fiscal year's data are only used starting six months after the "
        "fiscal year ends, and they expire after eighteen months, so every score only uses "
        "information investors actually had at the time."))

    # 4. Model
    heading(doc, "4. Model")
    para(doc, (
        "Each month, I convert each ratio into a percentile rank within the sample, and the "
        "HALO score is the average of a stock's available ranks (at least four of six). "
        "Stocks are then sorted into five equal groups (quintiles) by score. The strategy "
        "buys the most capital-intensive quintile (Q5) and shorts the least (Q1), with equal "
        "weights, and rebalances every month. Trading costs are 10 basis points per dollar "
        "traded on both buys and sells. To test whether the spread is just exposure to known "
        "risk factors, I estimate:"))
    equation(doc, ["r_t = α + β_1 MKT_t + β_2 SMB_t + β_3 HML_t + "
                   "β_4 RMW_t + β_5 CMA_t + β_6 UMD_t + ε_t ,"])
    para(doc, (
        "where r is the monthly net return of the Q5 minus Q1 portfolio and t indexes months. "
        "The betas show how much the strategy moves with the market, size, value, "
        "profitability, investment, and momentum factors. The intercept α is the part of "
        "the return the factors cannot explain, so it is the real test of a HALO premium: a "
        "positive and significant α would mean capital intensity earns something new."),
        indent=False)
    para(doc, (
        "I estimated five factor models. Model 1 is the CAPM, with the market only. Model 2 "
        "adds SMB and HML (Fama and French, 1993). Model 3 adds momentum (Carhart, 1997). "
        "Model 4 adds RMW and CMA, which is the full equation above. Model 5 adds monthly "
        "changes in the term spread (10-year minus 3-month Treasury) and the default spread "
        "(Baa minus Aaa) to see whether HALO is really a bet on rates or credit. All "
        "t-statistics use Newey-West standard errors with 6 lags (Newey and West, 1987). I "
        "also run Fama-MacBeth (1973) regressions of each stock's next-month return on its "
        "HALO score, controlling for size, book-to-market, profitability, asset growth, "
        "momentum, and leverage."))
    para(doc, (
        "To test whether Goldman's equal weights are the problem, I tuned the six weights on a "
        "0.1 grid to get the best net Sharpe ratio, re-tuning each year from 2008 to 2022 "
        "using only past data. I compared the result with 1,000 random weightings and with "
        "White's (2000) Reality Check, which adjusts for the fact that I searched over many "
        "blends. The weights were then frozen and the 2023 to 2025 holdout was run once. For "
        "regimes, I set the rules before computing the results: named episodes by date, value "
        "versus growth by the sign of HML over the prior 12 months, high inflation as CPI "
        "inflation above 3% in the prior month, and months when the 10-year yield rose or "
        "fell. Finally, since Goldman never measures obsolescence, I add three exploratory "
        "low-obsolescence ranks (low depreciation rate dp / ppegt, low R&D intensity "
        "xrd / sale, and low intangible share intan / at), with equal weights and no tuning."))

    # 5. Results
    heading(doc, "5. Results")
    heading(doc, "5.1 Returns and risk")
    para(doc, (
        "Table 1 shows that capital-intensive stocks did not earn more. Q5 earned "
        f"{pct(q5['mean_ann'])} a year, against {pct(q1['mean_ann'])} for Q1 and "
        f"{pct(mkt['mean_ann'])} for the market, with about the same volatility (around "
        f"{pct(q5['sd_ann'], 0)}). The long-short spread lost {pct(-ls['mean_ann'])} a year "
        f"after costs and {pct(-lsg['mean_ann'])} before costs, with {pct(ls['sd_ann'])} "
        f"volatility, a Sharpe ratio of {num(ls['sharpe'])}, and a maximum drawdown of "
        f"{pct(ls['max_drawdown'], 0)}. The t-statistic of {num(ls['t_premium_nw'])} means "
        "the spread cannot be told apart from zero, and it is negative before costs too. "
        "Figure 1 shows the same pattern over time: the quintiles move together until about "
        "2008, and then Q5 falls behind."))

    rows = []
    for name in ["Q1 (capital light)", "Q2", "Q3", "Q4", "Q5 (capital intensive)",
                 "Q5 minus Q1, gross", "Q5 minus Q1, net", "Market (CRSP value weight)",
                 "HML (value minus growth)", "CMA (conservative minus aggressive)"]:
        s = S.loc[name]
        rows.append([name, pct(s["mean_ann"]), pct(s["premium_ann"]), pct(s["sd_ann"]),
                     num(s["sharpe"]), num(s["t_premium_nw"])])
    rows.append(["Q5 minus Q1, net: holdout 2023 to 2025", pct(h_eq["mean_ann"]),
                 pct(h_eq["mean_ann"]), pct(h_eq["vol_ann"]), num(h_eq["sharpe"]),
                 num(h_eq["t_nw"])])
    table(doc, "Table 1. Average annual returns and risk, February 1996 to December 2022",
          ["Portfolio", "Avg. return", "Risk premium", "Std. dev.", "Sharpe", "t (premium)"],
          rows, [2.5, 0.85, 0.9, 0.8, 0.65, 0.8],
          note=("Equal-weight quintiles of the six-ratio score in the top 1,000 U.S. "
                "non-financial stocks. Returns are 12 times the monthly mean; standard "
                "deviation is annualized. Risk premium is the return minus the T-bill rate "
                "for long-only rows and the return itself for zero-cost spreads. t uses "
                "Newey-West standard errors with 6 lags. The last row is the sealed holdout."))
    figure(doc, R.res / "charts" / "quintile_growth.png",
           "Figure 1. Growth of $1 in each HALO score quintile, before costs, February 1996 "
           "to December 2022 (log scale). Q1 is the least and Q5 the most capital intensive.",
           width=5.0)

    heading(doc, "5.2 Factor models and correlations")
    para(doc, (
        f"In Model 1, the CAPM alpha is around {pct(capm['alpha_ann'])} a year "
        f"(t = {num(capm['alpha_t'])}) and the market beta is slightly negative "
        f"({num(capm['b_mktrf'])}). Once I add SMB and HML in Model 2, the picture becomes "
        f"clearer. The HML loading is strongly positive ({num(ff3['b_hml'])}, "
        f"t = {num(ff3['t_hml'])}) and SMB is negative ({num(ff3['b_smb'])}), which suggests "
        "that much of what HALO does is a tilt toward large value stocks. Adding momentum in "
        f"Model 3 changes almost nothing (UMD beta {num(carhart['b_umd'])}). In Model 4, the "
        f"full five-factor plus momentum model, alpha is {pct(ff6['alpha_ann'])} "
        f"(t = {num(ff6['alpha_t'])}). The CMA loading is positive ({num(ff6['b_cma'])}, "
        f"t = {num(ff6['t_cma'])}), which is the opposite sign from what the investment "
        "literature would predict for heavy spenders. This is likely because the top "
        "quintile is mostly mature utilities and energy firms whose total assets grow "
        f"slowly. Model 5 adds the rate factors and leaves alpha at {pct(rates['alpha_ann'])}. "
        f"The spread does lose money when credit spreads widen (default-spread beta "
        f"{num(rates['b_d_def'])}, t = {num(rates['t_d_def'])}), which fits Goldman's own "
        "warning that heavy-asset firms depend on cheap financing."))
    rows = []
    for model, label in [("CAPM", "Model 1: CAPM"), ("FF3", "Model 2: FF3"),
                         ("Carhart", "Model 3: Carhart"), ("FF5+UMD", "Model 4: FF5 + UMD"),
                         ("FF5+UMD+rates", "Model 5: + rates")]:
        f = R.f("replica_eq", model)

        def cell(c, f=f):
            return f"{num(f['b_' + c])} ({num(f['t_' + c], 1)})" if pd.notna(f.get("b_" + c)) \
                else ""
        rows.append([label, f"{pct(f['alpha_ann'], 1)} ({num(f['alpha_t'], 1)})",
                     cell("mktrf"), cell("smb"), cell("hml"), cell("rmw"), cell("cma"),
                     cell("umd"), num(f["r2"])])
    table(doc, "Table 2. Factor regressions of the net Q5 minus Q1 spread, 1996 to 2022",
          ["Model", "Alpha/yr", "MKT", "SMB", "HML", "RMW", "CMA", "UMD", "R²"],
          rows, [1.3, 0.85, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.45], size=8,
          note=(f"{n_months} monthly observations. Coefficients with Newey-West t-statistics "
                "(6 lags) in parentheses. Model 5 also includes monthly changes in the term "
                f"spread (beta {num(rates['b_d_term'])}) and the default spread (beta "
                f"{num(rates['b_d_def'])}, t = {num(rates['t_d_def'], 1)})."))

    para(doc, (
        f"Table 3 reports the correlation matrix. The HALO spread has a correlation of "
        f"{num(corr_hml)} with HML and {num(corr_cma)} with CMA, and {num(corr_mkt)} with the "
        "market. This supports Goldman's point that capital intensity moves with Value "
        "versus Growth, but the correlations are far from one, and regressing the spread on "
        "HML alone still leaves an alpha of "
        f"{pct(span['alpha_ann_on_hml']) if span is not None else 'n/a'}. The stock-level "
        "Fama-MacBeth regressions agree: once the six controls are added, the HALO score has "
        f"a t-statistic of {num(fm['t_nw'])}. The stocks behind the spread explain a lot of "
        f"this. On average, {pct(utils, 0)} of the top quintile are utilities and "
        f"{pct(energy, 0)} are energy firms, while business equipment (mostly technology) "
        f"makes up {pct(buseq, 0)} of the bottom quintile. In practice, HALO is largely a "
        "sector bet."))
    labels = ["HALO Q5-Q1 net", "Low obsolescence Q5-Q1 net", "MKT-RF", "SMB", "HML", "RMW",
              "CMA", "UMD"]
    short = ["HALO", "Low obs.", "MKT-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    rows = []
    for i, a in enumerate(labels):
        rows.append([short[i], *[num(R.corr.loc[a, b]) if j <= i else ""
                                 for j, b in enumerate(labels)]])
    table(doc, "Table 3. Correlations of monthly returns, 1996 to 2022",
          ["", *short], rows, [0.9, *[0.7] * 8], size=9,
          note=("HALO is the net Q5 minus Q1 spread on Goldman's six-ratio score. Low obs. is "
                "the exploratory low-obsolescence spread from Section 5.4."))

    heading(doc, "5.3 Regimes")
    para(doc, (
        "Table 4 splits the spread by regime, and this is where HALO looks most like a "
        f"rotation. The strategy lost {pct(-bust['mean_ann'])} a year in the dot-com bust, "
        f"{pct(-gfc['mean_ann'])} in the financial crisis, and {pct(-dec['mean_ann'])} a year "
        f"from 2010 to 2019 (t = {num(dec['t_nw'])}). It was about flat in the dot-com run-up "
        f"({pct(runup['mean_ann'], sign=True)}), earned {pct(covid['mean_ann'], sign=True)} in "
        f"the post-COVID recovery, and earned {pct(shock['mean_ann'], sign=True)} in the 2022 "
        "rate and inflation shock. The clearest split is inflation. When CPI inflation was "
        f"above 3%, the spread earned {pct(infl_hi['mean_ann'], sign=True)} a year "
        f"(t = {num(infl_hi['t_nw'])}, {int(infl_hi['months'])} months), and when it was "
        f"lower, the spread lost {pct(-infl_lo['mean_ann'])} (t = {num(infl_lo['t_nw'])}). "
        "This fits Goldman's story that HALO is a high-inflation trade."))
    para(doc, (
        "Value versus growth only matters in the same month. When HML is positive that month, "
        f"the spread earns {pct(v_mo['mean_ann'], sign=True)}, and when HML is negative it "
        f"loses {pct(-g_mo['mean_ann'])}, which is just the HML loading from Table 2 showing "
        "up again. But the sign of HML over the prior 12 months, which an investor would know "
        f"ahead of time, does not separate good months from bad "
        f"({pct(v_lead['mean_ann'], sign=True)} versus {pct(g_lead['mean_ann'], sign=True)}). "
        f"The 10-year yield split is also flat ({pct(y_up['mean_ann'], sign=True)} when "
        f"yields rose and {pct(y_dn['mean_ann'], sign=True)} when they fell). Since these are "
        "about ten splits of the same series, the inflation result is a description, not a "
        "trading rule. The holdout also started in 2023 with inflation above 3%, and the "
        "spread still lost money over 2023 to 2025."))
    rows = []
    for _, r in R.reg[R.reg["strategy"] == "replica_eq"].iterrows():
        if r["regime"].startswith("COVID crash"):
            continue
        rows.append([r["regime"], int(r["months"]), pct(r["mean_ann"]),
                     num(r["t_nw"]) if pd.notna(r["t_nw"]) else "", pct(r["mkt_excess_mean_ann"])])
    table(doc, "Table 4. Net Q5 minus Q1 spread by regime, 1996 to 2022",
          ["Regime", "Months", "Avg. return/yr", "t", "Market excess/yr"], rows,
          [3.4, 0.65, 1.0, 0.55, 1.1], size=8,
          note=("Trailing HML and CPI use information known at the start of the month. "
                "Same-month HML is descriptive only. The two-month COVID crash (2020-02 to "
                "2020-03) is left out of the table; the spread lost "
                f"{pct(-crash['cum_return'])} over it."))

    heading(doc, "5.4 Out of sample: tuning, the holdout, and obsolescence")
    para(doc, (
        "The tuning settled every year on about "
        f"{pct(tw['w_fas'], 0)} fixed asset share and {pct(tw['w_clr'], 0)} capital-labor "
        f"ratio. From 2008 to 2022, this blend had a Sharpe ratio of {num(oos_tu['sharpe'])}, "
        f"against {num(oos_eq['sharpe'])} for Goldman's equal weights, and it beat "
        f"{pct(R.comp['tuned_l1 percentile among random weightings'], 1)} of random "
        "weightings. However, it was still negative, and after searching 3,003 blends the "
        f"best in-sample result has a Reality Check p-value of {num(R.rc['p_one_sided'])}, "
        "so it is consistent with luck. In the 2023 to 2025 holdout (Table 5), equal weights "
        f"returned {pct(h_eq['mean_ann'])} a year (t = {num(h_eq['t_nw'])}) and the tuned "
        f"blend returned {pct(h_tu['mean_ann'])}. In 2025 alone, the capital-intensive "
        f"quintile beat the capital-light quintile by {pct(gold['top_vs_bottom_relative'])}. "
        "That is the same direction Goldman reports, but about a quarter of its European "
        f"number, and it is not significant (t = {num(g_eq['t_nw'])})."))
    para(doc, (
        "Adding obsolescence does not rescue the idea. The low-obsolescence composite is only "
        f"moderately related to the HALO score (rank correlation {num(rank_corr)}), and its "
        f"five-factor plus momentum alpha is {pct(lowobs['alpha_ff5umd_ann'])} "
        f"(t = {num(lowobs['alpha_ff5umd_t'])}). In other words, firms with low obsolescence "
        "risk earned lower risk-adjusted returns, not higher. Most of this comes from R&D: "
        f"low-R&D firms trail by around {pct(-lowrd['alpha_ff5umd_ann'])} a year after "
        "controls, which is consistent with Chan et al. (2001), who find that firms with "
        "high R&D relative to market value earn high later returns. A nine-metric HALO score "
        f"that combines both returned {pct(halo9['mean_ann'])} a year. This test was "
        "exploratory and run after the main results, so it should not be read as a formal "
        "rejection."))
    a_eq, a_tu = R.f("", "FF5+UMD", "oos"), R.f("", "FF5+UMD", "tuned")
    rows = [
        ["Equal weight (Goldman)", "2008 to 2022", pct(oos_eq["mean_ann"]),
         num(oos_eq["t_nw"]), num(oos_eq["sharpe"]),
         f"{pct(a_eq['alpha_ann'])} ({num(a_eq['alpha_t'], 1)})"],
        ["Tuned blend", "2008 to 2022", pct(oos_tu["mean_ann"]), num(oos_tu["t_nw"]),
         num(oos_tu["sharpe"]), f"{pct(a_tu['alpha_ann'])} ({num(a_tu['alpha_t'], 1)})"],
    ]
    for lab, s, name in [("Equal weight (Goldman)", h_eq, "replica_eq"),
                         ("Tuned blend", h_tu, "tuned_l1")]:
        a = R.hfr[(R.hfr["strategy"] == name) & (R.hfr["model"] == "FF5+UMD")].iloc[0]
        rows.append([lab, "Holdout 2023 to 2025", pct(s["mean_ann"]), num(s["t_nw"]),
                     num(s["sharpe"]), f"{pct(a['alpha_ann'])} ({num(a['alpha_t'], 1)})"])
    for lab, s in [("Equal weight (Goldman)", g_eq), ("Tuned blend", g_tu)]:
        rows.append([lab, "2025 only", pct(s["mean_ann"]), num(s["t_nw"]), num(s["sharpe"]),
                     ""])
    for lab, s in [("Nine-metric HALO score", halo9), ("Low obsolescence only", lowobs)]:
        rows.append([lab, "1996 to 2022", pct(s["mean_ann"]), num(s["t_nw"]), num(s["sharpe"]),
                     f"{pct(s['alpha_ff5umd_ann'])} ({num(s['alpha_ff5umd_t'], 1)})"])
    table(doc, "Table 5. Out-of-sample, holdout, and obsolescence tests (net Q5 minus Q1)",
          ["Strategy", "Window", "Avg. return/yr", "t", "Sharpe", "FF5+UMD alpha (t)"], rows,
          [1.8, 1.45, 0.95, 0.5, 0.6, 1.2], size=8,
          note=("Tuned weights come from the walk-forward and were frozen before the holdout "
                "was opened. Twelve months are too few for a factor regression in 2025."))

    heading(doc, "5.5 Robustness")
    para(doc, (
        f"None of {n_var} design changes produces a positive spread over 1996 to 2022. These "
        "include a smaller and a larger universe, adding financials, terciles and halves, "
        "value weighting, different reporting lags, ranking within industries, and trading "
        f"costs from 0 to 25 basis points. Average returns range from {pct(rob_min)} to "
        f"{pct(rob_max)} a year, and ranking within industries gives the result closest to "
        "zero, which again suggests that the sector mix drives most of what the score does."))

    # 6. Conclusion
    heading(doc, "6. Conclusion")
    para(doc, (
        "Capital intensity is related to U.S. stock returns in a way that is shaped heavily "
        "by the macro regime. Over 1996 to 2025, Goldman's HALO score did not earn a "
        "persistent premium. The spread is small and negative, it is not explained by the "
        "market, size, value, profitability, investment, or momentum factors, it does not "
        "turn positive under different designs, and it lost money in a holdout I only ran once. "
        "What the score does capture is a rotation: long utilities and energy, short "
        "technology, with a value tilt that pays off in high-inflation periods like 2022 and, "
        "more weakly, 2025."))
    para(doc, (
        "These findings are consistent with older work showing that heavy investment is not "
        "usually rewarded, and with Goldman's own point that HALO tracks Value versus Growth. "
        "For an active manager, HALO is a way to express a macro view on inflation and "
        "sectors, not a source of independent return. The results should not be viewed as "
        "proof that capital intensity can never be priced, since the sample covers only U.S. "
        "large and mid caps, the fundamentals are annual and lagged, and the regime and "
        "obsolescence results were examined after the main test. Future work could repeat "
        "the test on European stocks, where Goldman made the claim, and use quarterly data or "
        "a better measure of asset age to separate heavy assets from low obsolescence."))

    # References
    heading(doc, "References")
    refs = [
        "Carhart, M. M. (1997). On persistence in mutual fund performance. Journal of Finance, "
        "52(1), 57–82.",
        "Chan, L. K. C., Lakonishok, J., and Sougiannis, T. (2001). The stock market valuation "
        "of research and development expenditures. Journal of Finance, 56(6), 2431–2456.",
        "Cooper, M. J., Gulen, H., and Schill, M. J. (2008). Asset growth and the "
        "cross-section of stock returns. Journal of Finance, 63(4), 1609–1651.",
        "Fama, E. F., and French, K. R. (1993). Common risk factors in the returns on stocks "
        "and bonds. Journal of Financial Economics, 33(1), 3–56.",
        "Fama, E. F., and French, K. R. (2015). A five-factor asset pricing model. Journal of "
        "Financial Economics, 116(1), 1–22.",
        "Fama, E. F., and MacBeth, J. D. (1973). Risk, return, and equilibrium: Empirical "
        "tests. Journal of Political Economy, 81(3), 607–636.",
        "Jaisson, G., Oppenheimer, P., Bell, S., and Ferrannini, A. (2026). The HALO effect: "
        "Heavy assets, low obsolescence in the AI era. Goldman Sachs Research, Portfolio "
        "Strategy, 24 February.",
        "Kirillov, N., and Myagkov, P. (2026). Does basket assembly on HALO-score similarity "
        "improve the durability of pairs-trading strategies? SSRN Working Paper 7307298.",
        "Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, "
        "heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, "
        "55(3), 703–708.",
        "Titman, S., Wei, K. C. J., and Xie, F. (2004). Capital investments and stock returns. "
        "Journal of Financial and Quantitative Analysis, 39(4), 677–700.",
        "White, H. (2000). A reality check for data snooping. Econometrica, 68(5), "
        "1097–1126.",
    ]
    for ref in refs:
        p = para(doc, ref, indent=False, single=True, size=11)
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.5)
        p.paragraph_format.space_after = Pt(6)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--out", type=Path,
                        default=REPO_ROOT / "results" / "paper" / "HALO_paper.docx")
    args = parser.parse_args()
    out = build(Results(args.results), args.out)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
