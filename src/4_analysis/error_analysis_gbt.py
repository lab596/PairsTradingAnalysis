"""
Error analysis for the gradient-boosted tree (tuned), parallel to the logistic one.

Motivation: we moved to GBT precisely because it CAN use interactions and non-monotonic
feature effects that the linear model could not. Yet it did not beat logistic. This script
asks WHY: do the GBT's confident-but-losing trades still look like its confident winners,
and does the tree actually use the 'secondary' features (z_vol, hedge) that we hoped would
separate them?

Compares:
  - feature profile of confident winners (TP) vs confident losers (FP) in the top-20%
  - GBT permutation importance (does it lean on secondary features or still just abs_z?)
  - overlap: are the GBT's confident trades the SAME ones logistic was confident about?

Output: out/model_analysis/gradient_boosting/error_analysis/
  gbt_error_profile.csv
  gbt_error_analysis.png

Run from the project root:  python src/error_analysis_gbt.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'out/model_analysis/gradient_boosting/error_analysis'
os.makedirs(OUT, exist_ok=True)
ALL_FEATURES = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'z_vol_20d',
                'vix_prev1d', 'sector_etf_mom_20d_prev1d', 'halflife_d', 'eg_p_maxlag1', 'eg_p_aic',
                'hedge', 'formation_corr', 'spread_sd_pct']
FEATS_NO_ENTRY = [f for f in ALL_FEATURES if f != 'entry_z']

data = pd.read_csv('out/model_ready_causal.csv')
train = data[data.split == 'train']
val = data[data.split == 'validation'].copy()

# tuned GBT (the best-PR-AUC tree)
gbt = HistGradientBoostingClassifier(loss='log_loss', class_weight='balanced',
                                     learning_rate=0.1, max_depth=4, max_iter=500,
                                     min_samples_leaf=20, l2_regularization=1.0,
                                     early_stopping=True, validation_fraction=0.15,
                                     n_iter_no_change=20, random_state=42)
gbt.fit(train[ALL_FEATURES], train['label'])
val['p_gbt'] = gbt.predict_proba(val[ALL_FEATURES])[:, 1]

# logistic combo_best, to compare WHICH trades each model is confident about
w = train['net_pnl_usd'].abs().clip(upper=train['net_pnl_usd'].abs().quantile(0.99))
w = (w / w.mean()).values
logm = Pipeline([('impute', SimpleImputer(strategy='median')),
                 ('scale', StandardScaler()),
                 ('model', LogisticRegression(C=0.01, class_weight='balanced',
                                              max_iter=5000, random_state=42))])
logm.fit(train[FEATS_NO_ENTRY], train['label'], model__sample_weight=w)
val['p_log'] = logm.predict_proba(val[FEATS_NO_ENTRY])[:, 1]

# ---- confident winners vs losers (top-20% by GBT confidence) ----
v = val.sort_values('p_gbt', ascending=False).reset_index(drop=True)
n_top = int(round(0.20 * len(v)))
top = v.iloc[:n_top]
tp = top[top.label == 1]
fp = top[top.label == 0]
print(f'GBT top-{n_top} confident trades: {len(tp)} winners, {len(fp)} losers')

compare = ['abs_z', 'z_vol_20d', 'hedge', 'spread_sd_pct', 'halflife_d', 'eg_p_maxlag1',
           'vix_prev1d', 'z_vel_5d']
rows = []
for f in compare:
    rows.append({'feature': f, 'TP_median': round(tp[f].median(), 3),
                 'FP_median': round(fp[f].median(), 3)})
prof = pd.DataFrame(rows)
prof.to_csv(f'{OUT}/gbt_error_profile.csv', index=False)
print('\nconfident winners (TP) vs losers (FP) - median feature values:')
print(prof.to_string(index=False))

# ---- does the GBT actually USE the secondary features? permutation importance ----
imp = permutation_importance(gbt, val[ALL_FEATURES], val['label'],
                             scoring='average_precision', n_repeats=20, random_state=42)
fi = pd.Series(imp.importances_mean, index=ALL_FEATURES).sort_values(ascending=False)
print('\nGBT permutation importance (drop in PR-AUC when shuffled):')
print(fi.round(4).to_string())

# ---- do GBT and logistic rank the SAME trades as confident? ----
log_top = set(val.sort_values('p_log', ascending=False).head(n_top).index)
gbt_top = set(val.sort_values('p_gbt', ascending=False).head(n_top).index)
overlap = len(log_top & gbt_top) / n_top
print(f'\noverlap of top-20% confident trades (GBT vs logistic): {overlap:.1%}')

# ---- figure ----
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
xp = np.arange(len(compare))
ax[0].bar(xp - 0.2, prof['TP_median'], 0.4, label='winners (TP)', color='#2a9d8f')
ax[0].bar(xp + 0.2, prof['FP_median'], 0.4, label='losers (FP)', color='#e76f51')
ax[0].set_xticks(xp); ax[0].set_xticklabels(compare, rotation=45, ha='right')
ax[0].set_ylabel('median feature value')
ax[0].set_title('GBT confident winners vs losers (top-20%, 2025)')
ax[0].legend()

fi_top = fi.head(8)
ax[1].barh(range(len(fi_top))[::-1], fi_top.values, color='#8338ec')
ax[1].set_yticks(range(len(fi_top))[::-1]); ax[1].set_yticklabels(fi_top.index)
ax[1].set_xlabel('permutation importance (drop in PR-AUC)')
ax[1].set_title('GBT feature importance')
plt.tight_layout()
plt.savefig(f'{OUT}/gbt_error_analysis.png', dpi=120)
plt.close(fig)
print(f'\nsaved -> {OUT}/')
