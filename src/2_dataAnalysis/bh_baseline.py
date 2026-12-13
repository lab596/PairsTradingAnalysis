"""
BH BASELINE - do pairs that survive Benjamini-Hochberg (FDR 5%) trade better?

Benjamini-Hochberg controls the False Discovery Rate across the many cointegration
tests run each year. In this pipeline it is recorded (phase1_eg_all.csv -> bh_survives)
but NOT used to filter pairs. This script asks whether that unused flag is a useful
quality signal: it compares trades on BH-surviving pairs vs BH-failing pairs, on
hit rate and net P/L, split by train/validation. If BH-survivors clearly win, BH is a
cheap baseline the model should beat.

Join: bh_survives lives per pair in phase1_eg_all.csv (keyed by cycle + unordered pair).
      Trades live in model_ready_causal.csv (keyed by cycle + pair 'y/x'). We attach
      bh_survives to every trade by matching on cycle + the unordered pair.

Run from project root:  python src/data_analysis/bh_baseline.py
Writes: out/data_analysis/bh_baseline.csv , out/data_analysis/bh_baseline.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = 'out/data_analysis'
os.makedirs(OUT_DIR, exist_ok=True)

trades = pd.read_csv('out/model_ready_causal.csv')
eg = pd.read_csv('out/phase1_eg_all.csv')

# unordered pair key on both sides so A/B and B/A match
eg['key'] = eg['cycle'] + '|' + eg.apply(lambda r: '/'.join(sorted([r['a'], r['b']])), axis=1)
bh_map = dict(zip(eg['key'], eg['bh_survives']))
trades['key'] = trades['cycle'] + '|' + trades.apply(lambda r: '/'.join(sorted([r['y'], r['x']])), axis=1)
trades['bh'] = trades['key'].map(bh_map)

missing = trades['bh'].isna().sum()
if missing:
    print(f'warning: {missing} trades could not be matched to a bh flag (dropped from analysis)')
trades = trades.dropna(subset=['bh'])
trades['bh'] = trades['bh'].astype(bool)


def stats(g):
    return pd.Series({
        'trades': len(g),
        'hit_rate': round(g.label.mean(), 4),
        'total_net_usd': round(g.net_pnl_usd.sum(), 2),
        'avg_net_usd': round(g.net_pnl_usd.mean(), 4),
    })


# ---- headline table: BH survivor vs not, by split ----
rows = []
for split in ['train', 'validation', 'all']:
    g = trades if split == 'all' else trades[trades.split == split]
    for bh in [True, False]:
        sub = g[g.bh == bh]
        s = stats(sub)
        s['split'] = split
        s['bh_survives'] = bh
        rows.append(s)
summary = pd.DataFrame(rows)[['split', 'bh_survives', 'trades', 'hit_rate', 'total_net_usd', 'avg_net_usd']]
summary.to_csv(f'{OUT_DIR}/bh_baseline.csv', index=False)

print('=' * 66)
print('BH SURVIVORS vs BH FAILERS  (trades on model_ready_causal.csv)')
print('=' * 66)
with pd.option_context('display.width', 160):
    print(summary.to_string(index=False))

overall_hit = trades.label.mean()
print(f'\noverall hit rate (ignoring BH): {overall_hit:.4f}')
share = trades.bh.mean()
print(f'share of trades on BH-surviving pairs: {share:.1%}')

# ---- figure ----
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Does Benjamini-Hochberg survival predict better trades?  (BH is recorded but NOT used to filter)',
             fontsize=13)
colors = {True: '#2a9d8f', False: '#e76f51'}
splits = ['train', 'validation']
xp = np.arange(len(splits)); w = 0.38


def vals_for(metric, bh):
    return [summary[(summary.split == s) & (summary.bh_survives == bh)][metric].iloc[0] for s in splits]


# (1) hit rate
for k, bh in enumerate([True, False]):
    b = ax[0].bar(xp + (k - 0.5) * w, vals_for('hit_rate', bh), w,
                  label=f'BH survives = {bh}', color=colors[bh])
    ax[0].bar_label(b, fmt='%.3f', fontsize=8)
ax[0].axhline(overall_hit, color='black', ls='--', lw=1, label=f'overall {overall_hit:.3f}')
ax[0].set_xticks(xp); ax[0].set_xticklabels(splits); ax[0].set_ylabel('hit rate')
ax[0].set_title('(1) Hit rate: survivors vs failers'); ax[0].legend(fontsize=8)

# (2) average net P/L per trade
for k, bh in enumerate([True, False]):
    b = ax[1].bar(xp + (k - 0.5) * w, vals_for('avg_net_usd', bh), w,
                  label=f'BH survives = {bh}', color=colors[bh])
    ax[1].bar_label(b, fmt='%.2f', fontsize=8)
ax[1].axhline(0, color='black', lw=0.8)
ax[1].set_xticks(xp); ax[1].set_xticklabels(splits); ax[1].set_ylabel('avg net P/L per trade ($)')
ax[1].set_title('(2) Avg P/L per trade'); ax[1].legend(fontsize=8)

# (3) how many trades sit in each bucket (reliability context)
counts = [[summary[(summary.split == s) & (summary.bh_survives == bh)]['trades'].iloc[0] for s in splits]
          for bh in [True, False]]
for k, bh in enumerate([True, False]):
    b = ax[2].bar(xp + (k - 0.5) * w, counts[k], w, label=f'BH survives = {bh}', color=colors[bh])
    ax[2].bar_label(b, fmt='%d', fontsize=8)
ax[2].set_xticks(xp); ax[2].set_xticklabels(splits); ax[2].set_ylabel('number of trades')
ax[2].set_title('(3) Trade counts (sample size)'); ax[2].legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.94])
png = f'{OUT_DIR}/bh_baseline.png'
plt.savefig(png, dpi=120)
print(f'\nsaved table -> {OUT_DIR}/bh_baseline.csv')
print(f'saved plot  -> {png}')
