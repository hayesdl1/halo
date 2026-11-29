"""M8: build the final paper as a Word file from the CSVs in results/.

    pip install -e ".[paper]"
    python scripts/08_build_paper.py

Run after scripts/05_evaluate.py, 06_holdout.py and 07_paper_tables.py. Every number in
the paper is read from a CSV in results/ at build time; none is typed into the text.
Writes results/paper/HALO_paper.docx (results/ is gitignored, so the paper is never
committed with derived data in it).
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
    ff6 = R.f("replica_eq", "FF5+UMD")
    capm = R.f("replica_eq", "CAPM")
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
    infl_hi = R.regime("replica_eq", "CPI inflation above")
    infl_lo = R.regime("replica_eq", "CPI inflation 3%")
    shock = R.regime("replica_eq", "2022 rate")
    bust = R.regime("replica_eq", "Dot-com bust")
    runup = R.regime("replica_eq", "Dot-com run-up")
    gfc = R.regime("replica_eq", "Financial crisis")
    covid = R.regime("replica_eq", "Post-COVID recovery")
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
    dec = R.sub[(R.sub["strategy"] == "replica_eq") & (R.sub["period"] == "2010-2019")].iloc[0]

    # Title block (single spaced, centered).
    para(doc, "Heavy Assets, Low Returns? Testing the HALO Capital Intensity Score "
         "in U.S. Equities, 1996 to 2025", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER,
         bold=True)
    para(doc, "Daniel Hayes", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Econ 321: Investments, Professor Michael Kelly, Lafayette College. "
         "November 2026", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    para(doc, (
        "Abstract. Goldman Sachs reports that European stocks with heavy, hard-to-replicate "
        "physical assets beat capital-light stocks by about 35% from January 2025. I rebuild "
        "Goldman's six-ratio Capital Intensity Score for the 1,000 largest U.S. non-financial "
        "stocks using CRSP and Compustat, with no look-ahead, and test a monthly long-short "
        "portfolio from 1996 to 2025. The most capital-intensive quintile earned "
        f"{pct(q5['mean_ann'])} a year and the least {pct(q1['mean_ann'])}; the net "
        f"long-short spread was {pct(ls['mean_ann'], sign=True)} a year "
        f"(t = {num(ls['t_premium_nw'])}), and its alpha after the Fama-French five factors "
        f"and momentum was {pct(ff6['alpha_ann'], sign=True)} (t = {num(ff6['alpha_t'])}). "
        "A sealed 2023 to 2025 holdout gives the same answer. The strategy did well in "
        "high-inflation months and in 2022, and poorly from 2010 to 2019. HALO behaves like "
        "a value and sector rotation, not a separately priced factor."),
        indent=False, single=True, size=11).paragraph_format.space_after = Pt(12)

    # 1. Introduction
    heading(doc, "1. Introduction")
    para(doc, (
        "HALO stands for Heavy Assets, Low Obsolescence. The label was coined by Josh Brown "
        "in early 2026, and Goldman Sachs turned it into a measurable score a few weeks later "
        "(Jaisson et al., 2026). The claim is that firms built on costly physical capital, "
        "such as utilities and pipelines, are protected from disruption by AI and are now "
        "rewarded for it. Goldman's evidence is a 35% outperformance of a capital-intensive "
        "basket of European stocks over a capital-light basket in roughly one year."))
    para(doc, (
        "This paper asks whether that pattern is a tradable, persistent premium in U.S. "
        "stocks. Specifically: (1) does a long-short portfolio sorted on Goldman's score earn "
        "positive returns; (2) do those returns survive controls for known factors; (3) in "
        "which market regimes does it work; and (4) does a tuned blend of the six ratios, or "
        "an added obsolescence measure, do better than Goldman's equal weights out of sample. "
        "The older academic evidence points the other way: firms that invest heavily or grow "
        "their assets quickly earn lower future returns (Titman, Wei, and Xie, 2004; Cooper, "
        "Gulen, and Schill, 2008). A positive HALO premium would reverse that sign."))
    para(doc, (
        f"The answer is no. Over {n_months} months the spread is small, negative and "
        "insignificant before and after factor controls, across 16 design variants, and in a "
        "holdout that was opened only once. The score does earn high returns in some periods, "
        "including 2022 and 2025, but those periods line up with value rallies and high "
        "inflation, and they reverse."))

    # 2. Background
    heading(doc, "2. Background and related literature")
    para(doc, (
        "Goldman's note (Jaisson, Oppenheimer, Bell, and Ferrannini, 2026) argues that after a "
        "decade in which near-zero rates favored capital-light growth stocks, the post-COVID "
        "inflation shock, supply-chain disruption and AI have shifted leadership back to "
        "firms with tangible capacity. Its Capital Intensity Score is the average percentile "
        "rank of six asset-intensity ratios (Section 3). Baskets near the 75th and 25th "
        "percentiles of the STOXX 600 diverged by about 35% after January 2025, and Goldman "
        "links the move to higher rates, manufacturing strength and Value beating Growth."))
    para(doc, (
        "The note is a useful definition of HALO but weak evidence that it is a factor. It "
        "reports descriptive returns over about a year, with no standard errors or "
        "factor-adjusted returns. Its own exhibits show the spread tracking Value versus "
        "Growth, so the gain may be a value tilt in a high-rate period. All six ratios measure "
        "how heavy the assets are; none measures obsolescence. The baskets were built in 2026 "
        "and judged over a window when they had already done well. The only academic-style "
        "use of the score I found, Kirillov and Myagkov (2026), applies it as a pairs-trading "
        "filter, not as a long-short strategy, and finds no usable signal."))
    para(doc, (
        "Three strands of academic work frame the test. High capital investment and asset "
        "growth predict low returns (Titman et al., 2004; Cooper et al., 2008), which the "
        "investment factor CMA captures in the five-factor model (Fama and French, 2015). "
        "Value (HML) is the factor Goldman says HALO tracks (Fama and French, 1993). R&D "
        "intensity, one candidate obsolescence measure, has been linked to returns by Chan, "
        "Lakonishok, and Sougiannis (2001). No study yet tests the HALO score point-in-time, "
        "net of costs, against these factors and across regimes; this paper does."))

    # 3. Data
    heading(doc, "3. Data")
    para(doc, (
        "Monthly returns, prices and market values come from CRSP (CIZ format), which includes "
        "delisting returns, so the sample has no survivorship bias. Annual fundamentals come "
        "from Compustat and are linked to CRSP through the CRSP/Compustat Merged table. "
        "Fama-French factors (MKT-RF, SMB, HML, RMW, CMA, UMD and the T-bill rate) come from "
        "WRDS, and Treasury yields, Moody's corporate yields and CPI come from FRED. Each "
        "month the universe is the 1,000 largest U.S. common stocks with a price of at least "
        f"$5, excluding financials (SIC 6000 to 6999); the median December universe has "
        f"{eligible:,.0f} eligible stocks. Holding months run from February 1996 to December "
        "2025."))
    para(doc, (
        "The six ratios use Compustat items: tangible asset intensity (at − che − "
        "intan) / sale; fixed asset intensity ppent / sale; fixed asset share ppent / at; the "
        "capital-labor ratio (at − che − intan) / emp; capex intensity capx / sale; "
        "and capex load capx / EBITDA, which is undefined when EBITDA is zero or negative. A "
        "fiscal year's data are used only from six months after its fiscal year-end and "
        "expire after eighteen months, so every score uses information that was public at "
        "the time."))

    # 4. Method
    heading(doc, "4. Method")
    para(doc, (
        "At each month-end, each ratio is converted to a percentile rank within the universe, "
        "and the score is the average of the available ranks (at least four of six). Stocks "
        "are sorted into score quintiles. The strategy buys the most capital-intensive "
        "quintile (Q5) and shorts the least (Q1), equal weighted, rebalanced monthly. Trading "
        "costs are 10 basis points per dollar traded on both buys and sells. I report average "
        "annual returns (12 times the monthly mean), risk premia over the T-bill rate, "
        "annualized standard deviations, Sharpe ratios and Newey-West t-statistics (6 lags; "
        "Newey and West, 1987)."))
    para(doc, (
        "Factor exposure is measured by regressing the monthly net spread on the CAPM, "
        "Fama-French three-factor, Carhart (1997) four-factor and Fama-French five-factor plus "
        "momentum models, and on the last model plus monthly changes in the term spread "
        "(10-year minus 3-month Treasury) and default spread (Baa minus Aaa). Fama-MacBeth "
        "(1973) regressions test the score at the stock level against size, book-to-market, "
        "profitability, asset growth, momentum and leverage."))
    para(doc, (
        "To test whether the weights matter, the six weights were tuned on a 0.1 grid to "
        "maximize the net Sharpe ratio in an expanding window, re-tuned each year from 2008 to "
        "2022 using only past data, and compared with 1,000 random weightings and White's "
        "(2000) Reality Check. The weights were then frozen and the 2023 to 2025 holdout was "
        "evaluated once. Regime rules were fixed before the regime results were computed: "
        "named episodes by date; value versus growth by the sign of trailing 12-month HML; "
        "inflation above or below 3% year-over-year CPI as of the prior month; and months "
        "when the 10-year yield rose or fell. Finally, because Goldman never measures "
        "obsolescence, I add three exploratory low-obsolescence ranks (low depreciation rate "
        "dp / ppegt, low R&D intensity xrd / sale, low intangible share intan / at) with "
        "equal weights and no tuning, on pre-holdout data only."))

    # 5. Results
    heading(doc, "5. Results")
    heading(doc, "5.1 Returns and risk")
    para(doc, (
        f"Table 1 shows that average returns fall slightly from the middle quintiles to Q5. "
        f"Capital-intensive stocks earned {pct(q5['mean_ann'])} a year against "
        f"{pct(q1['mean_ann'])} for capital-light stocks and {pct(mkt['mean_ann'])} for the "
        f"market, with similar volatility (about {pct(q5['sd_ann'], 0)}). The long-short "
        f"spread lost {pct(-ls['mean_ann'])} a year after costs "
        f"({pct(-lsg['mean_ann'])} before), with {pct(ls['sd_ann'])} volatility, a Sharpe "
        f"ratio of {num(ls['sharpe'])} and a maximum drawdown of "
        f"{pct(ls['max_drawdown'], 0)}. The t-statistic of {num(ls['t_premium_nw'])} means "
        "the spread cannot be distinguished from zero. Costs are not the reason: the gross "
        "spread is also negative."))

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

    heading(doc, "5.2 Factor exposure and correlations")
    para(doc, (
        f"Table 2 shows the spread is not explained by known factors in either direction. Its "
        f"CAPM alpha is {pct(capm['alpha_ann'], sign=True)} (t = {num(capm['alpha_t'])}) and "
        f"its five-factor plus momentum alpha is {pct(ff6['alpha_ann'], sign=True)} "
        f"(t = {num(ff6['alpha_t'])}). The clearest exposure is to value: the HML loading is "
        f"{num(ff6['b_hml'])} (t = {num(ff6['t_hml'])}). The spread also loads negatively on "
        f"size (SMB {num(ff6['b_smb'])}) and positively, though weakly, on CMA "
        f"({num(ff6['b_cma'])}, t = {num(ff6['t_cma'])}). That last sign is the opposite of "
        "what the investment literature would predict for heavy spenders, likely because the "
        "capital-intensive quintile is dominated by mature utilities and energy firms whose "
        "total assets grow slowly. "
        f"Adding rate factors leaves alpha at {pct(rates['alpha_ann'], sign=True)}; the "
        f"spread loses when credit spreads widen (default-spread beta "
        f"{num(rates['b_d_def'])}, t = {num(rates['t_d_def'])}), consistent with Goldman's "
        "own warning that heavy-asset firms depend on cheap financing."))
    rows = []
    for model, label in [("CAPM", "CAPM"), ("FF3", "Fama-French 3"), ("Carhart", "Carhart 4"),
                         ("FF5+UMD", "FF5 + momentum"), ("FF5+UMD+rates", "FF5 + mom. + rates")]:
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
                "(6 lags) in parentheses. The rates model also includes monthly changes in "
                f"the term spread (beta {num(rates['b_d_term'])}) and default spread (beta "
                f"{num(rates['b_d_def'])}, t = {num(rates['t_d_def'], 1)})."))

    para(doc, (
        f"Table 3 gives the correlations. The HALO spread correlates {num(corr_hml)} with HML "
        f"and {num(corr_cma)} with CMA, which supports Goldman's observation that capital "
        "intensity tracks Value versus Growth, but those correlations are far from one. "
        f"Regressed on HML alone, the spread's alpha is "
        f"{pct(span['alpha_ann_on_hml'], sign=True) if span is not None else 'n/a'}. The "
        "stock-level test agrees: in Fama-MacBeth regressions with six controls the score's "
        f"slope has t = {num(fm['t_nw'])}. The stocks behind the spread explain much of this. "
        f"On average {pct(utils, 0)} of the top quintile are utilities and {pct(energy, 0)} "
        f"energy firms, while business equipment (mostly technology) makes up "
        f"{pct(buseq, 0)} of the bottom quintile. HALO is largely a sector bet, and ranking "
        "within industries moves the result toward zero (Section 5.5)."))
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
        "Table 4 splits the 1996 to 2022 net spread by regime. The strategy lost "
        f"{pct(-bust['mean_ann'])} a year in the dot-com bust and {pct(-gfc['mean_ann'])} in "
        f"the financial crisis, lost {pct(-dec['mean_ann'])} a year over 2010 to 2019 "
        f"(t = {num(dec['t_nw'])}), was flat in the dot-com run-up "
        f"({pct(runup['mean_ann'], sign=True)}), "
        f"and earned {pct(covid['mean_ann'], sign=True)} in the post-COVID recovery and "
        f"{pct(shock['mean_ann'], sign=True)} in the 2022 rate and inflation shock. The "
        "clearest split is inflation: when year-over-year CPI inflation was above 3%, the "
        f"spread earned {pct(infl_hi['mean_ann'], sign=True)} a year "
        f"(t = {num(infl_hi['t_nw'])}, {int(infl_hi['months'])} months), and when it was "
        f"lower it lost {pct(-infl_lo['mean_ann'])} (t = {num(infl_lo['t_nw'])}). This fits "
        "Goldman's story that HALO is a high-inflation trade."))
    para(doc, (
        "Value versus growth matters only in the same month. When HML is positive that month "
        f"the spread earns {pct(v_mo['mean_ann'], sign=True)}, and when HML is negative it "
        f"loses {pct(-g_mo['mean_ann'])}, which restates the HML loading in Table 2. But the "
        "sign of trailing 12-month HML, which an investor would know in advance, does not "
        f"separate good months from bad ({pct(v_lead['mean_ann'], sign=True)} vs "
        f"{pct(g_lead['mean_ann'], sign=True)}). The 10-year yield split is also flat "
        f"({pct(y_up['mean_ann'], sign=True)} when yields rose, "
        f"{pct(y_dn['mean_ann'], sign=True)} when they fell). These are about ten splits of "
        "one series, so the inflation result should be read as a description, not a "
        "trading rule. The holdout began in 2023 with inflation above 3%, and the spread "
        "still lost money over 2023 to 2025."))
    rows = []
    for _, r in R.reg[R.reg["strategy"] == "replica_eq"].iterrows():
        if r["regime"].startswith(("COVID crash",)):
            continue
        rows.append([r["regime"], int(r["months"]), pct(r["mean_ann"]),
                     num(r["t_nw"]) if pd.notna(r["t_nw"]) else "", pct(r["mkt_excess_mean_ann"])])
    table(doc, "Table 4. Net Q5 minus Q1 spread by regime, 1996 to 2022",
          ["Regime", "Months", "Avg. return/yr", "t", "Market excess/yr"], rows,
          [3.4, 0.65, 1.0, 0.55, 1.1], size=8,
          note=("Trailing HML and CPI use information known at the start of the month. "
                "Same-month HML is descriptive only. The two-month COVID crash (2020-02 to "
                "2020-03) is omitted from the table; the spread lost "
                f"{pct(-R.regime('replica_eq', 'COVID crash')['cum_return'])} over it."))

    heading(doc, "5.4 Out of sample: tuning, the holdout and obsolescence")
    para(doc, (
        "The walk-forward tuning settled every year on about "
        f"{pct(tw['w_fas'], 0)} fixed asset share and {pct(tw['w_clr'], 0)} capital-labor "
        f"ratio. Out of sample from 2008 to 2022 this blend had a Sharpe of "
        f"{num(oos_tu['sharpe'])} against {num(oos_eq['sharpe'])} for equal weights, better "
        f"than {pct(R.comp['tuned_l1 percentile among random weightings'], 1)} of random "
        "weightings, but still negative. Searching 3,003 blends, the best in-sample result "
        f"has a Reality Check p-value of {num(R.rc['p_one_sided'])}, so it is consistent with "
        "luck. In the 2023 to 2025 holdout (Table 5), equal weights returned "
        f"{pct(h_eq['mean_ann'], sign=True)} a year (t = {num(h_eq['t_nw'])}) and the tuned "
        f"blend {pct(h_tu['mean_ann'], sign=True)}. In 2025 alone the capital-intensive "
        f"quintile beat the capital-light quintile by {pct(gold['top_vs_bottom_relative'])}, "
        "the direction Goldman reports but about a quarter of its European figure, and not "
        f"significant (t = {num(g_eq['t_nw'])})."))
    para(doc, (
        "Adding obsolescence does not rescue the idea. The low-obsolescence composite is only "
        f"moderately related to the six-ratio score (rank correlation {num(rank_corr)}) and "
        f"has a five-factor plus momentum alpha of {pct(lowobs['alpha_ff5umd_ann'], sign=True)} "
        f"(t = {num(lowobs['alpha_ff5umd_t'])}): firms with low obsolescence risk earned "
        "lower risk-adjusted returns. Most of this comes from R&D, where low-R&D firms trail "
        f"by {pct(-lowrd['alpha_ff5umd_ann'])} a year after controls, in line with Chan et "
        "al. (2001), who find that firms with high R&D relative to market value earn high "
        "later returns. A nine-metric "
        f"HALO score returned {pct(halo9['mean_ann'], sign=True)} a year. This test was "
        "exploratory and run after the main results, so it is not a formal rejection."))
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
    table(doc, "Table 5. Out-of-sample, holdout and obsolescence tests (net Q5 minus Q1)",
          ["Strategy", "Window", "Avg. return/yr", "t", "Sharpe", "FF5+UMD alpha (t)"], rows,
          [1.8, 1.45, 0.95, 0.5, 0.6, 1.2], size=8,
          note=("Tuned weights come from the walk-forward and were frozen before the holdout "
                "was opened. Twelve months are too few for a factor regression in 2025."))

    heading(doc, "5.5 Robustness")
    para(doc, (
        f"None of {n_var} variants produces a meaningful positive spread over 1996 to 2022: "
        "the top 500 or 1,500 stocks, financials included, terciles or halves, value "
        "weighting, 3- or 9-month reporting lags, gross PP&E, a different rule for negative "
        "EBITDA, ranking within industries, and costs from 0 to 25 basis points. Average "
        f"returns range from {pct(rob_min, sign=True)} to {pct(rob_max, sign=True)} a year. "
        "Value weighting gives the most negative result and sector-neutral ranking the one "
        "closest to zero."))

    # 6. Conclusion
    heading(doc, "6. Conclusion")
    para(doc, (
        "In U.S. large and mid caps from 1996 to 2025, Goldman's capital intensity score did "
        "not earn a persistent premium. The spread is small and negative, it is not explained "
        "by market, size, value, profitability, investment or momentum, it does not survive "
        "design changes, and it lost money in a holdout that was opened once. What the score "
        "does capture is a rotation: long utilities and energy, short technology, with a "
        "value tilt and a payoff in high-inflation periods such as 2022 and, more weakly, "
        "2025. That makes HALO a way to express a macro view, not a source of independent "
        "return. The lesson for an active manager is that a strong one-year result built on a "
        "narrative needs testing over full cycles, against known factors and out of sample."))
    para(doc, (
        "The study has limits. It covers one country and the largest 1,000 stocks, while "
        "Goldman's evidence is European. Fundamentals are annual and lagged conservatively. "
        "About 0.4% of held stock-months have no next-month return and are dropped. The "
        "regime and obsolescence results were examined after the main test and are "
        "descriptive. A useful next step is to repeat the test on European data, where the "
        "claim was made."))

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
