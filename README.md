# Classification of Successful Statistical Arbitrage

Machine-learning filter for statistical pairs trading on the S&P 500. We predict whether a
cointegration-triggered trade will be profitable after costs, and study how loss functions and
optimization choices shape model behaviour.

**Repository:** https://github.com/lab596/PairsTradingAnalysis

## Replication Instructions

All commands are run from the **project root**. Scripts read inputs from `inputs/` and write
all figures, tables, and metrics to `out/`. Random seeds are fixed (`random_state=42`) and
package versions are pinned in `requirements.txt`.

### 1. Setup
```
git clone https://github.com/lab596/PairsTradingAnalysis.git
cd PairsTradingAnalysis
pip install -r requirements.txt          # Python 3.10
```

### 2. Input data (frozen — no download required)
- `inputs/sp500.csv` — S&P 500 constituents + GICS sub-industry
- `inputs/sp500_px_dev_to_2025.csv` — daily adjusted closes, 2016–2025
- `inputs/market_context_dev_to_2025.csv` — VIX + 11 sector ETFs, 2016–2025
- `inputs/sha256.txt` — checksums for integrity verification
- `inputs/sp500_px_2026_SEALED.csv` — sealed 2026 prices (read **only** by the backtest)

### 3. Build the dataset  → `out/`
```
python src/1_dataBuilder/1_findPairs.py 
python src/1_dataBuilder/2_makeFeatures.py 
```
Optional verification helpers:
```
python src/1_dataBuilder/auditData.py         
python src/1_dataBuilder/explainTrade.py
```

### 4. Exploratory data analysis  → `out/data_analysis/`
```
python src/2_dataAnalysis/sweep_thresholds.py
python src/2_dataAnalysis/plot_sweep.py
python src/2_dataAnalysis/compare_deadlines.py
python src/2_dataAnalysis/bh_baseline.py
python src/2_dataAnalysis/univariate_features.py
```

### 5. Models  → `out/model_analysis/`
```
python src/3_models/logistic_regression.py
python src/3_models/gradient_boosting.py 
```

### 6. Loss / optimization / error analysis  → `out/model_analysis/`
```
python src/4_analysis/loss_and_optimizer.py
python src/4_analysis/error_analysis.py
python src/4_analysis/error_analysis_gbt.py
python src/4_analysis/walk_forward_cv.py
python src/4_analysis/cross_model_comparison.py
```

### 7. Final sealed out-of-sample test  → `out/model_analysis/backtest_2026/`
```
python src/5_backtest/backtest_2026.py
```
> The 2026 data is read **only** by this script and was never used during development. Run it last.

