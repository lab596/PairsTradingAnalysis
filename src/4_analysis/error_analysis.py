"""
Error analysis for the logistic-regression model: what do the confident-but-WRONG
trades look like? Compares the feature profile of the model's high-confidence
false positives (predicted win, actually lost money) vs its true positives.

Output:
  out/model_analysis/logistic_regression/error_analysis/error_profile.csv
  out/model_analysis/logistic_regression/error_analysis/error_analysis.png

Run from the project root:  python src/error_analysis.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'out/model_analysis/logistic_regression/error_analysis'
os.makedirs(OUT, exist_ok=True)
FEATURES = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'z_vol_20d',
            'vix_prev1d', 'sector_etf_mom_20d_prev1d', 'halflife_d', 'eg_p_maxlag1', 'eg_p_aic',
            'hedge', 'formation_corr', 'spread_sd_pct']

data = pd.read_csv('out/model_ready_causal.csv')
train = data[data.split == 'train']
val = data[data.split == 'validation'].copy()

pipe_imp = SimpleImputer(strategy='median').fit(train[FEATURES])
pipe_scl = StandardScaler().fit(pipe_imp.transform(train[FEATURES]))
clf = LogisticRegression(class_weight='balanced', C=1.0, max_iter=5000, random_state=42)
clf.fit(pipe_scl.transform(pipe_imp.transform(train[FEATURES])), train['label'])

val['p'] = clf.predict_proba(pipe_scl.transform(pipe_imp.transform(val[FEATURES])))[:, 1]
val = val.sort_values('p', ascending=False).reset_index(drop=True)

# top-20% most confident trades, split into winners (TP) and losers (FP)
n_top = int(round(0.20 * len(val)))
top = val.iloc[:n_top]
tp = top[top.label == 1]
fp = top[top.label == 0]
print(f'Top-{n_top} confident trades: {len(tp)} winners (TP), {len(fp)} losers (FP)')
print(f'FP share of P/L loss: ${fp.net_pnl_usd.sum():.2f} from {len(fp)} losing trades')

# compare feature medians: FP vs TP
compare_feats = ['abs_z', 'spread_sd_pct', 'halflife_d', 'eg_p_maxlag1', 'z_vol_20d',
                 'vix_prev1d', 'hedge', 'formation_corr']
rows = []
for f in compare_feats:
    rows.append({'feature': f,
                 'TP_median': round(tp[f].median(), 3),
                 'FP_median': round(fp[f].median(), 3),
                 'all_top_median': round(top[f].median(), 3)})
prof = pd.DataFrame(rows)
prof.to_csv(f'{OUT}/error_profile.csv', index=False)
print(prof.to_string(index=False))

# figure: median feature value, TP vs FP, among the confident trades
fig, ax = plt.subplots(figsize=(11, 6))
xp = np.arange(len(compare_feats))
ax.bar(xp - 0.2, prof['TP_median'], 0.4, label='winners (TP)', color='#2a9d8f')
ax.bar(xp + 0.2, prof['FP_median'], 0.4, label='losers (FP)', color='#e76f51')
ax.set_xticks(xp); ax.set_xticklabels(compare_feats, rotation=45, ha='right')
ax.set_ylabel('median feature value')
ax.set_title('Error analysis: confident winners vs confident losers (top-20%, 2025)')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/error_analysis.png', dpi=120)
plt.close(fig)
print(f'saved -> {OUT}/')
