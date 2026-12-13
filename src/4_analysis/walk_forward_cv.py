"""
Walk-forward (time-series) cross-validation for the two best models.

Standard k-fold CV is INVALID here: it would scatter years and recurring pairs across
train/validation folds, leaking the future and leaking pair identity. Instead we expand
the training window one year at a time and validate on the next year:

    fold -> train years        -> validate year
      1     2017-2018             2019
      2     2017-2019             2020
      3     2017-2020             2021
      4     2017-2021             2022
      5     2017-2022             2023
      6     2017-2023             2024
      7     2017-2024             2025   (the usual validation year)

This respects chronology (never trains on the future) and gives 7 validation estimates
instead of 1, so we can report mean +/- std and see year-to-year stability. It does NOT
create new data - it only estimates performance more reliably (addresses NOISE in the
metric, not the signal ceiling).

2026 IS NEVER USED HERE - it stays sealed for the final backtest.

Models compared (frozen "best" configs):
  logistic combo_best : drop entry_z, dollar-weighted, C=0.01
  gbt tuned           : lr=0.1, depth=4, min_samples_leaf=20, class-weighted

Output: out/model_analysis/walk_forward_cv/
  wfcv_per_fold.csv     one row per (model, fold)
  wfcv_summary.csv      mean +/- std per model
  wfcv_pr_auc.png       PR-AUC per year, both models

Run from the project root:  python src/walk_forward_cv.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'out/model_analysis/walk_forward_cv'
os.makedirs(OUT, exist_ok=True)
ALL_FEATURES = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'z_vol_20d',
                'vix_prev1d', 'sector_etf_mom_20d_prev1d', 'halflife_d', 'eg_p_maxlag1', 'eg_p_aic',
                'hedge', 'formation_corr', 'spread_sd_pct']
FEATS_NO_ENTRY = [f for f in ALL_FEATURES if f != 'entry_z']

data = pd.read_csv('out/model_ready_causal.csv')
data['year'] = data['cycle'].str[1:].astype(int)        # 'T2019' -> 2019
assert data['year'].max() <= 2025, 'walk-forward CV must never see 2026'

VALIDATE_YEARS = list(range(2019, 2026))                 # 2019..2025 (2026 excluded)


def dollar_weights(df):
    w = df['net_pnl_usd'].abs().clip(upper=df['net_pnl_usd'].abs().quantile(0.99))
    return (w / w.mean()).values


def fit_logistic(tr):
    pipe = Pipeline([('impute', SimpleImputer(strategy='median')),
                     ('scale', StandardScaler()),
                     ('model', LogisticRegression(C=0.01, class_weight='balanced',
                                                  max_iter=5000, random_state=42))])
    pipe.fit(tr[FEATS_NO_ENTRY], tr['label'], model__sample_weight=dollar_weights(tr))
    return pipe, FEATS_NO_ENTRY


def fit_gbt(tr):
    m = HistGradientBoostingClassifier(loss='log_loss', class_weight='balanced',
                                       learning_rate=0.1, max_depth=4, max_iter=500,
                                       min_samples_leaf=20, l2_regularization=1.0,
                                       early_stopping=True, validation_fraction=0.15,
                                       n_iter_no_change=20, random_state=42)
    m.fit(tr[ALL_FEATURES], tr['label'])
    return m, ALL_FEATURES


MODELS = {'logistic_combo_best': fit_logistic, 'gbt_tuned': fit_gbt}

rows = []
for model_name, fit_fn in MODELS.items():
    for vy in VALIDATE_YEARS:
        tr = data[data.year < vy]
        va = data[data.year == vy]
        if len(tr) == 0 or va['label'].sum() == 0:
            continue
        model, feats = fit_fn(tr)
        p = model.predict_proba(va[feats])[:, 1]
        base = va['label'].mean()
        # economic top-20%
        e = va[['net_pnl_usd', 'label']].copy(); e['p'] = p
        e = e.sort_values('p', ascending=False)
        n20 = max(1, int(round(0.20 * len(e))))
        rows.append({'model': model_name, 'validate_year': vy, 'n_val': len(va),
                     'n_winners': int(va['label'].sum()), 'base_rate': round(base, 4),
                     'pr_auc': round(average_precision_score(va['label'], p), 4),
                     'roc_auc': round(roc_auc_score(va['label'], p), 4),
                     'pr_auc_lift': round(average_precision_score(va['label'], p) - base, 4),
                     'pnl_top20': round(e.iloc[:n20]['net_pnl_usd'].sum(), 2)})

per_fold = pd.DataFrame(rows)
per_fold.to_csv(f'{OUT}/wfcv_per_fold.csv', index=False)
print('PER-FOLD (walk-forward):')
print(per_fold.to_string(index=False))

# summary: mean +/- std across folds, per model
summary = (per_fold.groupby('model')
           .agg(pr_auc_mean=('pr_auc', 'mean'), pr_auc_std=('pr_auc', 'std'),
                pr_auc_lift_mean=('pr_auc_lift', 'mean'), pr_auc_lift_std=('pr_auc_lift', 'std'),
                roc_auc_mean=('roc_auc', 'mean'), folds=('pr_auc', 'size'))
           .round(4).reset_index())
summary.to_csv(f'{OUT}/wfcv_summary.csv', index=False)
print('\nSUMMARY (mean +/- std across folds):')
print(summary.to_string(index=False))

# plot PR-AUC per year, both models, with the per-year base rate
fig, ax = plt.subplots(figsize=(10, 6))
for model_name, c in [('logistic_combo_best', '#2a9d8f'), ('gbt_tuned', '#8338ec')]:
    d = per_fold[per_fold.model == model_name]
    ax.plot(d.validate_year, d.pr_auc, '-o', color=c, label=f'{model_name} PR-AUC')
base_by_year = per_fold.groupby('validate_year')['base_rate'].first()
ax.plot(base_by_year.index, base_by_year.values, '--', color='red', label='no-skill base rate (per year)')
ax.set_xlabel('validation year'); ax.set_ylabel('PR-AUC')
ax.set_title('Walk-forward CV: PR-AUC per year (2026 excluded)')
ax.grid(True, alpha=0.3); ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/wfcv_pr_auc.png', dpi=120)
plt.close(fig)
print(f'\nsaved -> {OUT}/')
