"""
Cross-model comparison: best logistic regression vs best gradient-boosted tree.

Retrains the two chosen "best" models on identical data/features/split, then overlays:
  - PR curves (with the no-skill baseline)
  - cumulative P/L curves (economic)
  - cumulative hit-rate curves
and writes one master metrics table. This is the centerpiece evidence that two very
different model families converge to the same weak ceiling.

Best logistic = combo_best   : drop entry_z + dollar-weighted + C=0.01
Best GBT       = tuned        : lr=0.1, depth=4, min_samples_leaf=20, class-weighted

Output: out/model_analysis/cross_model/
  cross_model_pr_curves.png
  cross_model_economic_curves.png
  cross_model_comparison.csv

Run from the project root:  python src/cross_model_comparison.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             precision_recall_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'out/model_analysis/cross_model'
os.makedirs(OUT, exist_ok=True)
ALL_FEATURES = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'z_vol_20d',
                'vix_prev1d', 'sector_etf_mom_20d_prev1d', 'halflife_d', 'eg_p_maxlag1', 'eg_p_aic',
                'hedge', 'formation_corr', 'spread_sd_pct']
FEATS_NO_ENTRY = [f for f in ALL_FEATURES if f != 'entry_z']
TARGET = 'label'

data = pd.read_csv('out/model_ready_causal.csv')
train = data[data.split == 'train']
val = data[data.split == 'validation']
y_train, y_val = train[TARGET], val[TARGET]
base_rate = y_val.mean()

# dollar weights (train only) used by the best logistic model
w_train = train['net_pnl_usd'].abs().clip(upper=train['net_pnl_usd'].abs().quantile(0.99))
w_train = (w_train / w_train.mean()).values

# ---- best LOGISTIC: combo_best (drop entry_z, dollar-weighted, C=0.01) ----
log_pipe = Pipeline([('impute', SimpleImputer(strategy='median')),
                     ('scale', StandardScaler()),
                     ('model', LogisticRegression(C=0.01, class_weight='balanced',
                                                  max_iter=5000, random_state=42))])
log_pipe.fit(train[FEATS_NO_ENTRY], y_train, model__sample_weight=w_train)
p_log = log_pipe.predict_proba(val[FEATS_NO_ENTRY])[:, 1]

# ---- best GBT: tuned (lr=0.1, depth=4, leaf=20) ----
gbt = HistGradientBoostingClassifier(loss='log_loss', class_weight='balanced',
                                     learning_rate=0.1, max_depth=4, max_iter=500,
                                     min_samples_leaf=20, l2_regularization=1.0,
                                     early_stopping=True, validation_fraction=0.15,
                                     n_iter_no_change=20, random_state=42)
gbt.fit(train[ALL_FEATURES], y_train)
p_gbt = gbt.predict_proba(val[ALL_FEATURES])[:, 1]

models = {'logistic (combo_best)': (p_log, '#2a9d8f'),
          'gradient boosting (tuned)': (p_gbt, '#8338ec')}


def econ_curve(p):
    e = val[['net_pnl_usd', 'label']].copy()
    e['p'] = p
    e = e.sort_values('p', ascending=False).reset_index(drop=True)
    e['cum_pnl'] = e['net_pnl_usd'].cumsum()
    e['frac'] = (np.arange(len(e)) + 1) / len(e)
    e['cum_hit'] = e['label'].expanding().mean()
    return e


# ---- metrics table ----
rows = []
for name, (p, _) in models.items():
    e = econ_curve(p)
    n20 = int(round(0.20 * len(e)))
    rows.append({'model': name,
                 'roc_auc': round(roc_auc_score(y_val, p), 4),
                 'pr_auc': round(average_precision_score(y_val, p), 4),
                 'log_loss': round(log_loss(y_val, p), 4),
                 'pnl_top20': round(e.iloc[:n20]['net_pnl_usd'].sum(), 2),
                 'hit_top20': round(e.iloc[:n20]['label'].mean(), 4)})
summary = pd.DataFrame(rows)
summary.to_csv(f'{OUT}/cross_model_comparison.csv', index=False)
print('=' * 60)
print('CROSS-MODEL COMPARISON (2025 validation)')
print('=' * 60)
print(summary.to_string(index=False))
print(f'no-skill baseline (base rate): {base_rate:.4f}')

# ---- PR curves overlaid ----
fig, ax = plt.subplots(figsize=(8, 6))
for name, (p, c) in models.items():
    prec, rec, _ = precision_recall_curve(y_val, p)
    pr = average_precision_score(y_val, p)
    ax.plot(rec, prec, color=c, lw=2, label=f'{name} (PR-AUC {pr:.3f})')
ax.axhline(base_rate, color='red', ls='--', lw=1.2, label=f'no-skill {base_rate:.3f}')
ax.set_xlabel('recall'); ax.set_ylabel('precision')
ax.set_title('PR curves: logistic vs gradient boosting (2025)')
ax.set_xlim(0, 1); ax.set_ylim(0, 0.5); ax.grid(True, alpha=0.3); ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/cross_model_pr_curves.png', dpi=120)
plt.close(fig)

# ---- economic curves overlaid ----
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Economic comparison: logistic vs gradient boosting (2025)', fontsize=13)
for name, (p, c) in models.items():
    e = econ_curve(p)
    ax[0].plot(e['frac'] * 100, e['cum_pnl'], color=c, label=name)
    ax[1].plot(e['frac'] * 100, e['cum_hit'], color=c, label=name)
ax[0].axhline(0, color='black', lw=0.8)
ax[0].set_xlabel('% of trades taken (most confident first)'); ax[0].set_ylabel('cumulative net P/L ($)')
ax[0].set_title('Cumulative P/L'); ax[0].legend(fontsize=8)
ax[1].axhline(base_rate, color='red', ls='--', lw=1, label=f'base rate {base_rate:.3f}')
ax[1].set_xlabel('% of trades taken (most confident first)'); ax[1].set_ylabel('cumulative hit rate')
ax[1].set_title('Hit rate vs baseline'); ax[1].legend(fontsize=8)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{OUT}/cross_model_economic_curves.png', dpi=120)
plt.close(fig)
print(f'\nsaved -> {OUT}/')
