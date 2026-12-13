# Classification of Successful Statistical Arbitrage

Machine-learning filter for statistical pairs trading on the S&P 500. We predict whether a
cointegration-triggered trade will be profitable after costs, and study how loss functions and
optimization choices shape model behaviour. Everything runs offline on frozen input data.

## Replication Instructions

All commands are run from the **project root**. Scripts read inputs from `inputs/` (and the
sealed 2026 file from `ai_initialExploration/`) and write all figures, tables, and metrics to
`out/`. Random seeds are fixed (`random_state=42`) and package versions are pinned in
`requirements.txt`.

### 1. Setup
```
git clone <repo-url>
cd PairsTrading
pip install -r requirements.txt          # Python 3.10
```

### 2. Input data (frozen — no download required)
- `inputs/sp500.csv` — S&P 500 constituents + GICS sub-industry
- `inputs/sp500_px_dev_to_2025.csv` — daily adjusted closes, 2016–2025
- `inputs/market_context_dev_to_2025.csv` — VIX + 11 sector ETFs, 2016–2025
- `inputs/sha256.txt` — checksums for integrity verification
- `ai_initialExploration/sp500_px_2026_SEALED.csv` — sealed 2026 prices (read **only** by the backtest)

### 3. Build the dataset  → `out/`
```
python src/1_dataBuilder/1_findPairs.py       # cointegrated pairs + simulated trades + labels  -> out/phase1_*.csv
python src/1_dataBuilder/2_makeFeatures.py    # feature matrix (the file models train on)       -> out/model_ready_causal.csv
```
Optional verification helpers (no pipeline dependency):
```
python src/1_dataBuilder/auditData.py         # verify inputs against sha256.txt + report missingness per year
python src/1_dataBuilder/explainTrade.py 0    # walk one trade from raw prices to its label (row index arg)
```

### 4. Exploratory data analysis  → `out/data_analysis/`
```
python src/2_dataAnalysis/sweep_thresholds.py      # entry/stop z-threshold sweep (train vs validation)
python src/2_dataAnalysis/plot_sweep.py            # threshold-sweep heatmaps
python src/2_dataAnalysis/compare_deadlines.py     # 10-day vs half-life deadline (frozen record)
python src/2_dataAnalysis/bh_baseline.py           # Benjamini-Hochberg significance baseline
python src/2_dataAnalysis/univariate_features.py   # per-feature hit-rate screen
```

### 5. Models  → `out/model_analysis/`
```
python src/3_models/logistic_regression.py    # baseline + variants (C-tuning, feature de-dup, dollar-weighted, combo)
python src/3_models/gradient_boosting.py       # GBT baseline, dollar-weighted, tuned, best-combo
```

### 6. Loss / optimization / error analysis  → `out/model_analysis/`
```
python src/4_analysis/loss_and_optimizer.py       # unweighted vs class-weighted BCE; GD vs SGD loss curves + LR stability
python src/4_analysis/error_analysis.py           # logistic confident-failure analysis
python src/4_analysis/error_analysis_gbt.py       # GBT confident-failure analysis
python src/4_analysis/walk_forward_cv.py          # time-series cross-validation, 2019–2025 (2026 excluded)
python src/4_analysis/cross_model_comparison.py   # logistic vs GBT, overlaid PR + economic curves
```

### 7. Final sealed out-of-sample test  → `out/model_analysis/backtest_2026/`
```
python src/5_backtest/backtest_2026.py        # one-shot 2026 backtest: naive (all triggers) vs ML-filtered (top 30%)
```
> The 2026 data is read **only** by this script and was never used during development. Run it last.

### Full reproduction in order
```
python src/1_dataBuilder/1_findPairs.py
python src/1_dataBuilder/2_makeFeatures.py
python src/2_dataAnalysis/sweep_thresholds.py
python src/2_dataAnalysis/plot_sweep.py
python src/2_dataAnalysis/compare_deadlines.py
python src/2_dataAnalysis/bh_baseline.py
python src/2_dataAnalysis/univariate_features.py
python src/3_models/logistic_regression.py
python src/3_models/gradient_boosting.py
python src/4_analysis/loss_and_optimizer.py
python src/4_analysis/error_analysis.py
python src/4_analysis/error_analysis_gbt.py
python src/4_analysis/walk_forward_cv.py
python src/4_analysis/cross_model_comparison.py
python src/5_backtest/backtest_2026.py
```

## Repository Layout
```
inputs/                         frozen input data + checksums
ai_initialExploration/          original exploratory code + sealed 2026 prices
src/
  1_dataBuilder/                build pairs, trades, labels, features (+ audit/explain helpers)
  2_dataAnalysis/               exploratory data analysis
  3_models/                     logistic regression and gradient-boosted tree models
  4_analysis/                   loss/optimizer studies, error analysis, cross-validation, cross-model comparison
  5_backtest/                   sealed 2026 out-of-sample test
out/
  phase1_*.csv, model_ready_*.csv   generated dataset
  data_analysis/                EDA figures and tables
  model_analysis/               model results, curves, metrics, and the backtest
requirements.txt                pinned dependencies (Python 3.10)
```

## Notes
- Data split: train = trading years 2017–2024, validation = 2025, sealed test = 2026.
- The backtest model uses 13 pair-intrinsic features (VIX and sector-ETF momentum are excluded,
  as frozen 2026 market-context data is unavailable; both had near-zero validation importance).
- 2026 is a partial year (Jan 2 – Nov 11, the data freeze date) and is reported as year-to-date.
