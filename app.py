"""
Streamlit app: Strategic Core 40/50/10
2270 Financial Modeling, Nova SBE, group assignment (optional application).

All calculations come from portfolio_core.py, the same engine the notebook
writes and uses. With the default settings the app reproduces Table 2 of the
prospectus.  Run locally:  streamlit run app.py
"""
import importlib
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import portfolio_core as pc

# A running Streamlit server keeps imported modules in memory, so after an update on
# GitHub it could pair the new app.py with the old engine. Reloading prevents that.
importlib.reload(pc)

# Prospectus defaults, read from the engine so the app always matches the notebook
EQ, BD, GD = (round(100 * pc.STRATEGY_WEIGHTS[k]) for k in ("SPY", "AGG", "GLD"))
NAME = f"Strategic Core {EQ}/{BD}/{GD}"
BENCH_EQ = round(100 * pc.BENCHMARK_WEIGHTS["SPY"])          # equity share of the benchmark
BENCH_CHOICES = [BENCH_EQ] + [e for e in (50, 60) if e != BENCH_EQ]

st.set_page_config(page_title=NAME, page_icon=":material/pie_chart:", layout="wide")

HERE = Path(__file__).parent
# One colour per series, used in every chart (checked for colour-blind separation).
COLORS = {"Your portfolio": "#2a78d6", "Prospectus default": "#2a78d6", "S&P 500": "#eb6834"}
BENCH_COLOR = "#1baf7a"
ASSET_COLORS = {"Equity": "#6250d6", "Bonds": "#008300", "Gold": "#eda100"}
GRID, MUTED = "#e8e5dc", "#5d5b55"

st.html((HERE / "style.css").read_text(encoding="utf-8").join(["<style>", "</style>"]))


# ---------------- Data ----------------
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading data from Yahoo Finance...")
def get_live_data():
    return pc.load_data(pc.START_DATE, pc.END_DATE, tries=2, wait=3)


def load():
    """The saved monthly returns load instantly; live Yahoo data only on request."""
    snapshot = pc.load_snapshot(HERE / pc.SNAPSHOT_PATH)
    period = f"{snapshot.index[0]:%b %Y} to {snapshot.index[-1]:%b %Y}"
    if st.session_state.get("live"):
        try:
            return get_live_data(), f"live download from Yahoo Finance, {period}"
        except Exception:
            st.session_state.live = False
            st.warning("Yahoo Finance did not respond, so the app is using the saved data.")
    return snapshot, f"Yahoo Finance monthly returns saved in the repository, {period}"


# ---------------- Calculations ----------------
@st.cache_data(max_entries=64, show_spinner=False)
def compare(data, weights, rule, threshold, tc_bps, bench_equity, show_default):
    """
    Your portfolio, the benchmark and the S&P 500 on the same months, built from the
    engine's own backtest() and performance_summary(). With the prospectus benchmark
    this is exactly pc.run_all(), plus the Value at Risk rows.
    """
    assets, rf = data[list(pc.ASSETS)], data["RF"]
    bench_label = f"{bench_equity}/{100 - bench_equity}"
    bench_name = f"{bench_label} benchmark"
    bench_weights = {"SPY": bench_equity / 100, "AGG": 1 - bench_equity / 100, "GLD": 0.0}

    runs = {"Your portfolio": pc.backtest(assets, weights, rule, threshold, tc_bps)}
    if show_default:
        runs["Prospectus default"] = pc.backtest(assets, pc.STRATEGY_WEIGHTS)
    runs[bench_name] = pc.backtest(assets, bench_weights, "Q", tc_bps=0)
    runs["S&P 500"] = pc.backtest(assets, pc.MARKET_WEIGHTS, "none", tc_bps=0)
    returns = pd.DataFrame({name: result["net"] for name, (result, _) in runs.items()})

    summary = pd.DataFrame({
        name: {**pc.performance_summary(returns[name], rf, returns["S&P 500"],
                                        returns[bench_name], bench_label),
               **pc.value_at_risk(returns[name]),
               **pc.trading_summary(result)}
        for name, (result, _) in runs.items()})
    summary.loc[[f"Tracking error p.a. (vs {bench_label})",
                 f"Information ratio (vs {bench_label})"], bench_name] = np.nan
    return returns, summary, runs["Your portfolio"][1], bench_name, bench_label


def meaning(row, s, b, bench):
    """One plain-English line per measure, for your portfolio."""
    v = s[row]
    if pd.isna(v):
        return "Not defined here: your portfolio is the same as the comparison series."
    if row == "Ann. average return":
        d = 100 * (v - b[row])
        return f"Average yearly return, {abs(d):.1f} pp {'above' if d >= 0 else 'below'} the {bench}."
    if row == "Ann. volatility":
        return f"How much yearly returns swing around the average; the {bench} swings {b[row]:.1%}."
    if row == "Sharpe ratio":
        return f"Return above T-bills per unit of risk; higher is better (the {bench}: {b[row]:.2f})."
    if row.startswith("Beta"):
        return f"Moves about {v:.2f} times as much as the S&P 500: a 10% market fall means roughly {10 * v:.1f}% for you."
    if row.startswith("Alpha p.a."):
        return "Yearly return beyond what the market exposure (beta) explains."
    if row == "Alpha t-stat":
        verdict = "so the alpha could be luck" if abs(v) < 2 else "so the alpha is unlikely to be luck"
        return f"{'Below' if abs(v) < 2 else 'Above'} 2 in absolute value, {verdict}."
    if row.startswith("Tracking error"):
        return f"Typical yearly gap between your return and the {bench}."
    if row.startswith("Information ratio"):
        return f"Extra return over the {bench} per unit of tracking error; negative means it earned less."
    if row == "CAGR":
        return f"Compound yearly growth of $1 (the {bench}: {b[row]:.1%})."
    if row == "Max drawdown":
        return f"Worst fall from a previous peak (the {bench}: {b[row]:.1%})."
    if row.startswith("VaR"):
        return f"In 1 month out of 20, the portfolio lost more than {v:.1%} (the {bench}: {b[row]:.1%})."
    if row.startswith("Expected shortfall"):
        return f"Average loss in those worst months (the {bench}: {b[row]:.1%})."
    if row == "Avg. annual turnover":
        return "Share of the portfolio traded each year to return to target."
    if row == "Avg. annual cost drag":
        return "Return lost to trading costs each year."
    if row == "Rebalancing trades":
        return "Number of times the portfolio traded back to target."
    return ""


# ---------------- Charts ----------------
def color_of(series):
    return COLORS.get(series, BENCH_COLOR)


def year_axis(dates, max_ticks):
    """Year labels every 1, 2, 5 or 10 years (e.g. 2005, 2010, 2015), the same on every chart."""
    span = dates.year.max() - dates.year.min()
    step = next(s for s in (1, 2, 5, 10) if span / s <= max_ticks)
    return alt.Axis(format="%Y", grid=False, tickCount={"interval": "year", "step": step})


def line_chart(df, fmt, height, label_ends=False, max_ticks=6, legend_columns=0):
    """Lines with fixed colours, a hover crosshair and no zoom (so the page scrolls normally)."""
    long = df.rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="Value")
    series = list(df.columns)
    legend = alt.Legend(orient="top", title=None, columns=legend_columns)  # 0 = one row
    color = alt.Color("Series:N", sort=series, legend=legend,
                      scale=alt.Scale(domain=series, range=[color_of(s) for s in series]))
    dash = alt.StrokeDash("Series:N", legend=None, scale=alt.Scale(
        domain=series, range=[[5, 4] if s == "Prospectus default" else [1, 0] for s in series]))
    base = alt.Chart(long).encode(
        x=alt.X("Date:T", title=None, axis=year_axis(df.index, max_ticks)),
        y=alt.Y("Value:Q", title=None, axis=alt.Axis(format=fmt, gridColor=GRID)))

    hover = alt.selection_point(fields=["Date"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)
    crosshair = alt.Chart(long).transform_pivot("Series", value="Value", groupby=["Date"]).mark_rule(
        color=MUTED, strokeWidth=1).encode(
        x="Date:T",
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("Date:T", format="%b %Y")]
                + [alt.Tooltip(f"{s}:Q", format=fmt) for s in series]).add_params(hover)

    layers = [base.mark_line(strokeWidth=2).encode(color=color, strokeDash=dash), crosshair]
    if label_ends:
        last = long[long["Date"] == long["Date"].max()]
        layers.append(alt.Chart(last).mark_text(align="left", dx=6, fontSize=12, color=MUTED).encode(
            x="Date:T", y="Value:Q", text=alt.Text("Value:Q", format=".2f")))
    return alt.layer(*layers).properties(height=height).configure_view(stroke=None)


def weights_chart(w):
    """Stacked month-end weights before rebalancing, equity at the bottom."""
    long = (w.rename(columns={"SPY": "Equity", "AGG": "Bonds", "GLD": "Gold"})
            .rename_axis("Date").reset_index().melt("Date", var_name="Asset", value_name="Weight"))
    order = list(ASSET_COLORS)
    long["order"] = long["Asset"].map(order.index)
    return alt.Chart(long).mark_area(stroke="#ffffff", strokeWidth=1).encode(
        x=alt.X("Date:T", title=None, axis=year_axis(w.index, 6)),
        y=alt.Y("Weight:Q", stack=True, title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", gridColor=GRID)),
        color=alt.Color("Asset:N", sort=order, legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=order, range=list(ASSET_COLORS.values()))),
        order="order:Q",
        tooltip=[alt.Tooltip("Date:T", format="%b %Y"), "Asset:N",
                 alt.Tooltip("Weight:Q", format=".1%")]).properties(height=260).configure_view(stroke=None)


# ---------------- HTML pieces ----------------
def header_html(s, b, bench, status, matches):
    def fact(label, row, fmt):
        return (f'<div class="fact"><dt>{label}</dt><dd>{s[row]:{fmt}}</dd>'
                f'<span class="cmp">{bench}: {b[row]:{fmt}}</span></div>')

    facts = "".join([
        fact("Annual return", "Ann. average return", ".2%"),
        fact("Volatility", "Ann. volatility", ".2%"),
        fact("Sharpe ratio", "Sharpe ratio", ".2f"),
        fact("Beta vs S&amp;P 500", "Beta (vs S&P 500)", ".2f"),
        fact("Max drawdown", "Max drawdown", ".1%"),
    ])
    note = f'<p class="status{" ok" if matches else ""}">{status}</p>'
    return f"""
<header class="sheet">
  <div class="sheet-top">
    <h1>{NAME}</h1>
    <p class="lede">A model portfolio of {EQ}% US equity (SPY), {BD}% US bonds (AGG) and {GD}% gold (GLD),
    rebalanced every quarter. Backtested Jan 2005 to Dec 2025 with the same code as our notebook.</p>
  </div>
  <dl class="facts">{facts}</dl>
  {note}
</header>"""


def table_html(formatted, notes):
    head = "".join(f"<th>{c}</th>" for c in formatted.columns)
    rows = "".join(
        f"<tr><th scope='row'>{row}<span class='sub'>{notes[row]}</span></th>"
        + "".join(f"<td class='num'>{v}</td>" for v in formatted.loc[row])
        + f"<td class='note'>{notes[row]}</td></tr>"
        for row in formatted.index)
    return (f"<div class='table-wrap'><table class='measures'><thead><tr><th>Measure</th>{head}"
            f"<th>What it means for your portfolio</th></tr></thead><tbody>{rows}</tbody></table></div>")


# ---------------- Page ----------------
header = st.empty()
data, source = load()

st.subheader("Change the assumptions")
with st.container(border=True, key="controls"):
    c_weights, c_rule, c_bench, c_years = st.columns([1.3, 1.1, 1.1, 1.2], gap="medium")
    with c_weights:
        eq = st.slider("Equity (SPY)", 0, 100, EQ, 5, format="%d%%")
        if eq < 100:
            gold = st.slider("Gold (GLD)", 0, 100 - eq, min(GD, 100 - eq), 1, format="%d%%")
        else:
            gold = 0
        bonds = 100 - eq - gold
        st.caption(f"Bonds (AGG) take the rest: **{bonds}%**")
    with c_rule:
        reb = st.selectbox("Rebalancing", list(pc.REBALANCE_LABELS), index=1,
                           format_func=pc.REBALANCE_LABELS.get)
        threshold = pc.DEFAULT_THRESHOLD
        if reb == "threshold":
            threshold = st.slider("Rebalance when a weight drifts more than", 1, 15, 5, 1,
                                  format="%d pp") / 100
        tc = st.slider("Transaction cost, one-way", 0, 100, int(pc.DEFAULT_TC_BPS), 5,
                       format="%d bps")
    with c_bench:
        bench_eq = st.selectbox("Benchmark", BENCH_CHOICES,
                                format_func=lambda e: f"{e}/{100 - e} SPY/AGG",
                                help="Equity/bond mix rebalanced quarterly without costs. The "
                                     f"prospectus uses {BENCH_EQ}/{100 - BENCH_EQ}, Banco Invest's "
                                     "equity/bond split.")
    with c_years:
        years = sorted(set(data.index.year))
        y0, y1 = st.select_slider("Sample period", options=years, value=(years[0], years[-1]))

sample = data.loc[str(y0):str(y1)]
weights = {"SPY": eq / 100, "AGG": bonds / 100, "GLD": gold / 100}
default_strategy = (weights == pc.STRATEGY_WEIGHTS and reb == pc.DEFAULT_REBALANCE
                    and tc == pc.DEFAULT_TC_BPS)
returns, summary, user_weights, bench, bench_label = compare(
    sample, weights, reb, threshold, tc, bench_eq, not default_strategy)
s, b = summary["Your portfolio"], summary[bench]
period = f"{sample.index[0]:%b %Y} to {sample.index[-1]:%b %Y}"

matches = default_strategy and bench_eq == BENCH_EQ and len(sample) == len(data)
if matches:
    status = (f"Prospectus settings, compared with the {bench_label} benchmark: "
              "these figures match Table 2 of the prospectus.")
else:
    status = (f"Your settings: {eq}% equity, {bonds}% bonds, {gold}% gold, "
              f"{pc.REBALANCE_LABELS[reb].lower()} rebalancing, {tc} bps, {period}, "
              f"compared with a {bench_label} benchmark.")
header.html(header_html(s, b, bench_label, status, matches))

# ---------------- Charts ----------------
with st.container(border=True):
    st.subheader(f"Growth of $1, {period}")
    st.altair_chart(line_chart(returns.apply(pc.cumulative), ".2f", 360, label_ends=True,
                               max_ticks=11, legend_columns=2), use_container_width=True)

left, right = st.columns(2, gap="medium")
with left, st.container(border=True):
    st.subheader("Fall from previous peak")
    dd = returns.drop(columns="Prospectus default", errors="ignore").apply(pc.drawdown)
    st.altair_chart(line_chart(dd, ".0%", 260, legend_columns=2), use_container_width=True)
with right, st.container(border=True):
    st.subheader("Your weights before each rebalance")
    st.altair_chart(weights_chart(user_weights), use_container_width=True)

# ---------------- Table ----------------
st.subheader("Performance measures")
notes = {row: meaning(row, s, b, f"{bench_label} benchmark") for row in summary.index}
st.html(table_html(pc.format_summary(summary), notes))

with st.container(horizontal=True):
    st.download_button("Table as CSV", summary.to_csv().encode(), "performance_measures.csv",
                       "text/csv", icon=":material/download:")
    st.download_button("Monthly returns as CSV", returns.to_csv().encode(), "monthly_returns.csv",
                       "text/csv", icon=":material/download:")

# ---------------- Data and definitions ----------------
st.subheader("Data and definitions")
st.markdown(f"Data: {source}. The notebook downloads the same series through the yfinance API.")
if not st.session_state.get("live"):
    st.button("Download fresh data from Yahoo Finance", icon=":material/refresh:",
              on_click=lambda: st.session_state.update(live=True))

with st.expander("Definitions and assumptions"):
    st.markdown(f"""
- **Data:** daily adjusted closes converted to month-end; returns are total returns net of ETF fees. Full sample Jan 2005 to Dec 2025.
- **Risk-free rate:** 3M US T-bill yield (`^IRX`) at the previous month-end, divided by 12.
- **Annualisation:** mean × 12, volatility × √12. **Beta is not annualised.**
- **Sharpe ratio:** annualised mean excess return / annualised volatility of excess return.
- **Alpha, beta:** OLS of monthly excess returns on the S&P 500 ETF's excess returns; alpha × 12.
- **Information ratio:** annualised mean return difference vs the benchmark / annualised tracking error.
- **VaR and expected shortfall (historical, 95%, one month):** the monthly loss exceeded in only the worst 5% of months, and the average loss in those months. Read from the actual returns; no normal distribution assumed.
- **Rebalancing:** checked at month-end with data known at that time; cost = turnover × bps. The initial purchase is not charged.
- **Benchmarks:** equity/bond mix of SPY and AGG rebalanced quarterly without costs ({BENCH_EQ}/{100 - BENCH_EQ} in the prospectus, Banco Invest's split, with AGG in place of 3-7 year Treasuries because IEI only starts in 2007); S&P 500 ETF buy and hold.
- Past performance is not a reliable indicator of future results. All figures in USD.
""")
