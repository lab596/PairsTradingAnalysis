"""
UNIVARIATE FEATURE SCREEN - does each feature, ON ITS OWN, say anything about the label?

For every numeric feature we:
  1. split TRAIN trades (2017-2024) into quantile bins (equal trade counts per bin),
  2. compute the hit rate (mean label) in each bin,
  3. compare to the overall train baseline.
A feature whose hit rate trends across bins carries marginal signal; a flat one does not.

Caveats (this is an exploratory screen, not feature selection):
  * univariate = marginal only; misses features that matter in COMBINATION.
  * quantile bins (equal counts) are fairer than equal-width but still a choice.
  * correlated features can tell the same story; this does not de-duplicate them.
  * TRAIN ONLY, so we never peek at validation while screening.

Run from project root:  python src/data_analysis/univariate_features.py
Writes: out/data_analysis/univariate_features.csv  (ranked signal strength)
        out/data_analysis/univariate_features.png  (one panel per feature)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = 'out/data_analysis'
os.makedirs(OUT_DIR, exist_ok=True)
N_BINS = 5

df = pd.read_csv('out/model_ready_causal.csv')
train = df[df.split == 'train'].copy()
baseline = train.label.mean()
print(f'train trades: {len(train)} | overall hit rate (baseline): {baseline:.4f}\n')

# features to screen: the 12 core + 3 extra numeric inputs (NOT ids, outcomes, or the target)
FEATURES = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'z_vol_20d',
            'vix_prev1d', 'sector_etf_mom_20d_prev1d', 'halflife_d', 'eg_p_maxlag1', 'eg_p_aic',
            'hedge', 'formation_corr', 'spread_sd_pct']


def bin_feature(s, n=N_BINS):
    """Quantile bins; fall back to fewer bins if the feature has heavy ties (e.g. side)."""
    s = s.dropna()
    for nb in range(n, 1, -1):
        try:
            b = pd.qcut(s, nb, duplicates='drop')
            if b.nunique() >= 2:
                return b, nb
        except Exception:
            continue
    return None, 0


rank_rows = []
per_feat_bins = {}
for feat in FEATURES:
    sub = train[[feat, 'label']].dropna()
    if sub[feat].nunique() <= 1:
        continue
    bins, _ = bin_feature(sub[feat])
    if bins is None:
        # discrete feature (e.g. side): group by value directly
        g = sub.groupby(feat)['label'].agg(['mean', 'size'])
        g.index = g.index.astype(str)
    else:
        sub = sub.loc[bins.index]
        g = sub.groupby(bins, observed=True)['label'].agg(['mean', 'size'])
        g.index = [f'{iv.left:.3g}..{iv.right:.3g}' for iv in g.index]
    per_feat_bins[feat] = g
    spread = g['mean'].max() - g['mean'].min()          # hit-rate range across bins
    # monotonic trend check: correlation of bin order with bin hit rate
    order = np.arange(len(g))
    trend = np.corrcoef(order, g['mean'].values)[0, 1] if len(g) > 1 else np.nan
    rank_rows.append({'feature': feat, 'n_bins': len(g),
                      'min_bin_hit': round(g['mean'].min(), 4),
                      'max_bin_hit': round(g['mean'].max(), 4),
                      'hit_spread': round(spread, 4),
                      'monotonic_trend_corr': round(trend, 3)})

rank = pd.DataFrame(rank_rows).sort_values('hit_spread', ascending=False).reset_index(drop=True)
rank.to_csv(f'{OUT_DIR}/univariate_features.csv', index=False)
print('SIGNAL STRENGTH (ranked by spread between best and worst bin hit rate):')
with pd.option_context('display.width', 160):
    print(rank.to_string(index=False))
print(f'\n(baseline hit rate = {baseline:.4f}; a flat feature has hit_spread ~ 0)')

# ---- figure: one panel per feature, ordered by signal strength ----
feats_ordered = rank['feature'].tolist()
ncol = 3
nrow = int(np.ceil(len(feats_ordered) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(16, 3.2 * nrow))
fig.suptitle(f'Univariate hit rate by feature bin (TRAIN only)  -  dashed line = baseline {baseline:.3f}',
             fontsize=13, y=1.0)
axes = axes.ravel()
for ax, feat in zip(axes, feats_ordered):
    g = per_feat_bins[feat]
    ax.bar(range(len(g)), g['mean'].values, color='#264653')
    ax.axhline(baseline, color='red', ls='--', lw=1)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(g.index, rotation=45, ha='right', fontsize=7)
    spread = rank[rank.feature == feat]['hit_spread'].iloc[0]
    ax.set_title(f'{feat}  (spread {spread:.3f})', fontsize=9)
    ax.set_ylabel('hit rate', fontsize=8)
for ax in axes[len(feats_ordered):]:
    ax.axis('off')
plt.tight_layout(rect=[0, 0, 1, 0.98])
png = f'{OUT_DIR}/univariate_features.png'
plt.savefig(png, dpi=120)
print(f'\nsaved table -> {OUT_DIR}/univariate_features.csv')
print(f'saved plot  -> {png}')
