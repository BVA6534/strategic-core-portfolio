"""
portfolio_core.py: calculation engine for the "Strategic Core 40/50/10" portfolio
(2270 Financial Modeling, Nova SBE, group assignment).

The notebook writes this exact file and the Streamlit app imports it, so the
prospectus, the notebook and the app all use the same calculations.

    1. Assumptions   fixed choices of the prospectus
    2. Data          Yahoo Finance download -> monthly returns
    3. Backtest      fixed target weights, drift, rebalancing, costs
    4. Measures      return, volatility, Sharpe, alpha, beta, IR, drawdown, VaR
    5. Run all       strategy + both benchmarks -> one summary table
"""
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ---------------------------------------------------------------------------
# 1. Assumptions
# ---------------------------------------------------------------------------
ASSETS = {
    "SPY": "SPDR S&P 500 ETF (US large-cap equity)",
    "AGG": "iShares Core US Aggregate Bond ETF (US investment-grade bonds)",
    "GLD": "SPDR Gold Shares (physical gold)",
}
RF_TICKER = "^IRX"  # 3-month US T-bill yield, annualised, in percent

STRATEGY_WEIGHTS = {"SPY": 0.40, "AGG": 0.50, "GLD": 0.10}
# Banco Invest's 40/60 equity/bond benchmark, with AGG as the bond leg
BENCHMARK_WEIGHTS = {"SPY": 0.40, "AGG": 0.60, "GLD": 0.00}
BENCHMARK_NAME = "40/60 benchmark"     # column label in all tables
BENCHMARK_SHORT = "40/60"              # label in "vs ..." rows
MARKET_WEIGHTS = {"SPY": 1.00, "AGG": 0.00, "GLD": 0.00}

# First price: end of Dec 2004 (GLD listed Nov 2004), so the first return is
# Jan 2005 and the last is Dec 2025. yfinance treats `end` as exclusive.
START_DATE = "2004-12-01"
END_DATE = "2026-01-01"

DEFAULT_REBALANCE = "Q"    # quarterly: end of Mar, Jun, Sep, Dec
DEFAULT_THRESHOLD = 0.05   # +/- 5 pp band, used only by the "threshold" rule
DEFAULT_TC_BPS = 10.0      # one-way cost, basis points of traded value
MONTHS = 12                # periods per year, for annualising

REBALANCE_LABELS = {
    "M": "Monthly",
    "Q": "Quarterly",
    "A": "Annual",
    "threshold": "Threshold band",
    "none": "Never (buy and hold)",
}


# ---------------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------------
def download_close(tickers, start, end, tries=3, wait=15):
    """Daily adjusted closes from Yahoo Finance. Retries if Yahoo rate-limits."""
    import yfinance as yf

    tickers = list(tickers)
    for attempt in range(tries):
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                          progress=False, threads=False)
        close = raw["Close"].reindex(columns=tickers)
        if len(close) and close.notna().any().all():   # every ticker has data
            close.index = close.index.tz_localize(None)
            return close
        if attempt < tries - 1:
            print(f"Download incomplete, retrying in {wait} s...")
            time.sleep(wait)
    raise RuntimeError("Yahoo Finance download failed. Wait a minute and rerun the cell.")


def download_prices(start=START_DATE, end=END_DATE, tries=3, wait=15):
    """Month-end adjusted prices of the three ETFs and the month-end T-bill yield."""
    close = download_close(list(ASSETS) + [RF_TICKER], start, end, tries, wait)
    monthly = close.resample("ME").last()      # last trading day of each month
    return monthly[list(ASSETS)], monthly[RF_TICKER].rename("IRX")


def build_returns(prices, irx):
    """
    Monthly simple returns of the ETFs plus the monthly risk-free rate.
    The risk-free rate for month t is the T-bill yield at the END of month t-1,
    divided by 12, so it is known when month t starts (no look-ahead).
    """
    data = prices.pct_change().rename_axis(columns=None)
    data["RF"] = irx.shift(1) / 100 / MONTHS
    data = data.iloc[1:]                       # first row has no return
    if data.isna().any().any():
        raise ValueError(f"Missing values:\n{data.isna().sum()}")
    return data


def load_data(start=START_DATE, end=END_DATE, tries=3, wait=15):
    """Download and build the monthly return panel in one step."""
    return build_returns(*download_prices(start, end, tries, wait))


# The app falls back to this copy of the return panel if Yahoo blocks the
# Streamlit server. The notebook always downloads through the API.
SNAPSHOT_PATH = "data/monthly_returns_snapshot.csv"


def save_snapshot(data, path=SNAPSHOT_PATH):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, float_format="%.12g")
    return path


def load_snapshot(path=SNAPSHOT_PATH):
    data = pd.read_csv(path, index_col=0, parse_dates=True)
    data.index.name = None
    return data


# ---------------------------------------------------------------------------
# 3. Backtest
# ---------------------------------------------------------------------------
def is_rebalance_month(date, rule):
    """Calendar rules: should we trade at the end of this month?"""
    return {"M": True,
            "Q": date.month in (3, 6, 9, 12),
            "A": date.month == 12}.get(rule, False)


def backtest(asset_returns, target_weights, rebalance=DEFAULT_REBALANCE,
             threshold=DEFAULT_THRESHOLD, tc_bps=DEFAULT_TC_BPS):
    """
    Fixed-weight portfolio whose weights drift between rebalancing dates.

    Each month t:
      1. Gross return  R = sum of (weight at start of month x asset return).
      2. Weights drift with the asset returns:  w = w x (1 + r) / (1 + R).
      3. At month-end, decide whether to trade, using only data known then:
           calendar rule  -> is this a rebalancing month?
           threshold rule -> is any weight more than `threshold` off target?
      4. If trading: turnover = sum |target - drifted weight|,
         cost = turnover x bps / 10,000, net return = (1 + R)(1 - cost) - 1,
         and weights go back to target.

    The initial purchase is not charged. ETF fees are already in the prices.

    Returns (result, weights): monthly gross/net/turnover/cost/rebalanced,
    and the drifted month-end weights before any trade.
    """
    target = pd.Series(target_weights, dtype=float).reindex(asset_returns.columns).fillna(0.0)
    if abs(target.sum() - 1) > 1e-8 or (target < 0).any():
        raise ValueError("Weights must be non-negative and sum to 1.")

    w = target.copy()
    rows, drifted = [], []
    for date, r in asset_returns.iterrows():
        gross = (w * r).sum()
        w = w * (1 + r) / (1 + gross)
        drifted.append(w.rename(date))

        if rebalance == "threshold":
            trade = (w - target).abs().max() > threshold
        else:
            trade = is_rebalance_month(date, rebalance)

        turnover = (target - w).abs().sum() if trade else 0.0
        cost = turnover * tc_bps / 10_000
        rows.append({"date": date, "gross": gross, "net": (1 + gross) * (1 - cost) - 1,
                     "turnover": turnover, "cost": cost, "rebalanced": bool(trade)})
        if trade:
            w = target.copy()

    return pd.DataFrame(rows).set_index("date"), pd.DataFrame(drifted)


# ---------------------------------------------------------------------------
# 4. Performance measures
# ---------------------------------------------------------------------------
def cumulative(ret):
    """Growth of $1, starting at 1 on the month-end before the first return."""
    start = pd.Series([1.0], index=[ret.index[0] - pd.offsets.MonthEnd(1)])
    return pd.concat([start, (1 + ret).cumprod()])


def drawdown(ret):
    """Fall from the previous peak of cumulative value (negative numbers)."""
    wealth = cumulative(ret)
    return wealth / wealth.cummax() - 1


def value_at_risk(ret, level=0.95):
    """
    Historical one-month Value at Risk and expected shortfall, as positive losses.
      VaR: the loss exceeded only in the worst (1 - level) of months, read
           directly from the actual monthly returns (no normal distribution assumed).
      Expected shortfall: the average loss in those worst months.
    """
    cutoff = ret.quantile(1 - level)
    return {f"VaR {level:.0%}, 1 month": -cutoff,
            f"Expected shortfall {level:.0%}, 1 month": -ret[ret <= cutoff].mean()}


def performance_summary(ret, rf, market, benchmark, bench_label=BENCHMARK_SHORT):
    """
    Performance measures of one monthly return series.
      ret: portfolio returns (net of costs)   rf: monthly risk-free rate
      market: S&P 500 ETF, for alpha and beta
      benchmark: 40/60 SPY/AGG portfolio, for tracking error and information ratio
    """
    excess = ret - rf
    # Alpha and beta: OLS of excess returns on market excess returns.
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = sm.OLS(excess.values, sm.add_constant((market - rf).values)).fit()
    alpha, beta = fit.params
    if fit.scale < 1e-14:          # market regressed on itself: perfect fit
        alpha, t_alpha = 0.0, np.nan
    else:
        t_alpha = fit.tvalues[0]

    active = ret - benchmark
    te = np.sqrt(MONTHS) * active.std()
    years = len(ret) / MONTHS
    return {
        "Ann. average return": MONTHS * ret.mean(),
        "Ann. volatility": np.sqrt(MONTHS) * ret.std(),
        "Sharpe ratio": MONTHS * excess.mean() / (np.sqrt(MONTHS) * excess.std()),
        "Beta (vs S&P 500)": beta,                       # not annualised
        "Alpha p.a. (vs S&P 500)": MONTHS * alpha,
        "Alpha t-stat": t_alpha,
        f"Tracking error p.a. (vs {bench_label})": te,
        f"Information ratio (vs {bench_label})": MONTHS * active.mean() / te if te > 1e-12 else np.nan,
        "CAGR": (1 + ret).prod() ** (1 / years) - 1,
        "Max drawdown": drawdown(ret).min(),
    }


def trading_summary(result):
    """Average yearly turnover and cost, and the number of rebalancing trades."""
    years = len(result) / MONTHS
    return {"Avg. annual turnover": result["turnover"].sum() / years,
            "Avg. annual cost drag": result["cost"].sum() / years,
            "Rebalancing trades": int(result["rebalanced"].sum())}


# ---------------------------------------------------------------------------
# 5. Run strategy and benchmarks
# ---------------------------------------------------------------------------
def run_all(data, weights=STRATEGY_WEIGHTS, rebalance=DEFAULT_REBALANCE,
            threshold=DEFAULT_THRESHOLD, tc_bps=DEFAULT_TC_BPS):
    """
    Backtest the strategy and both benchmarks on the same months:
      40/60 SPY/AGG, rebalanced quarterly without costs (an index)
      S&P 500 ETF, buy and hold
    Returns a dict with the monthly returns, risk-free rate, summary table,
    strategy trade detail and strategy weights.
    """
    assets, rf = data[list(ASSETS)], data["RF"]
    runs = {
        "Strategy": backtest(assets, weights, rebalance, threshold, tc_bps),
        BENCHMARK_NAME: backtest(assets, BENCHMARK_WEIGHTS, "Q", tc_bps=0),
        "S&P 500": backtest(assets, MARKET_WEIGHTS, "none", tc_bps=0),
    }
    returns = pd.DataFrame({name: result["net"] for name, (result, _) in runs.items()})

    summary = pd.DataFrame({
        name: {**performance_summary(returns[name], rf, returns["S&P 500"], returns[BENCHMARK_NAME]),
               **trading_summary(result)}
        for name, (result, _) in runs.items()})
    # The benchmark has no tracking error against itself.
    summary.loc[[f"Tracking error p.a. (vs {BENCHMARK_SHORT})", f"Information ratio (vs {BENCHMARK_SHORT})"],
                BENCHMARK_NAME] = np.nan

    return {"returns": returns, "rf": rf, "summary": summary,
            "strategy_detail": runs["Strategy"][0], "strategy_weights": runs["Strategy"][1]}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
PCT_ROWS = ("Ann. average return", "Ann. volatility", "Alpha p.a.", "Tracking error",
            "CAGR", "Max drawdown", "VaR", "Expected shortfall",
            "Avg. annual turnover", "Avg. annual cost drag")


def is_pct(row):
    """True if a summary row is shown as a percentage."""
    return str(row).startswith(PCT_ROWS)


def format_summary(table):
    """Readable copy of a summary table: percentages, ratios and counts as text."""
    def fmt(row):
        pattern = "{:.0f}" if row.name == "Rebalancing trades" else "{:.2%}" if is_pct(row.name) else "{:.2f}"
        return row.map(lambda v: "n/a" if pd.isna(v) else pattern.format(v))
    return table.apply(fmt, axis=1)
