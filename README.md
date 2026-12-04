# Strategic Core 40/50/10

Interactive backtest for our 2270 Financial Modeling (Nova SBE) group assignment.

**Live app:** https://strategic-core-portfolio.streamlit.app
**Repository:** https://github.com/BVA6534/strategic-core-portfolio
**Group:** CW (Louise Verbeelen, Miguel Crombois, Quinten Michael Goodman, João Bernardo Serra, Benedikt Von Alten)

## Strategy
- 40% US equity (SPY), 50% US aggregate bonds (AGG), 10% gold (GLD)
- Quarterly rebalancing to target weights, 10 bps one-way transaction cost
- Benchmarks: 40/60 SPY/AGG, Banco Invest's equity/bond split (quarterly, frictionless), and S&P 500 ETF (buy and hold). AGG stands in for the mandate's 3-7 year Treasuries (IEI), which only start in 2007.
- Data: Yahoo Finance via `yfinance`, monthly, Jan 2005 to Dec 2025; risk-free rate: 3M T-bill (`^IRX`)

In the app the user can change the target weights, the rebalancing rule (monthly, quarterly, annual, threshold band, never), the band width, transaction costs, the benchmark and the sample period, and compare the result with the prospectus default and both benchmarks.

## Files
| File | Purpose |
|---|---|
| `portfolio_core.py` | Calculation engine in five parts: assumptions, data, backtest, performance measures, run strategy and benchmarks. The notebook submitted on Moodle writes an identical copy of this file, so app and notebook give the same numbers. |
| `app.py` | Streamlit user interface: change the weights, rebalancing rule, transaction cost, benchmark (40/60, 50/50 or 60/40) and sample period |
| `style.css` | Page styling (header, performance table) |
| `.streamlit/config.toml` | App theme: colours and fonts |
| `requirements.txt` | Python dependencies |
| `data/monthly_returns_snapshot.csv` | Saved copy of the monthly return panel (same Yahoo Finance data as the notebook). The app opens with it so it loads instantly; the "Download fresh data from Yahoo Finance" button switches to a live download. |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Fork or clone this repository.
2. Go to share.streamlit.io, sign in with GitHub, click **Create app**.
3. Select the repository, branch `main`, main file `app.py`, then **Deploy**.

## Disclaimer
Educational project. Past performance is not a reliable indicator of future results.
