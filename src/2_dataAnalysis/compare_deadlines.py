"""
=============================================================================
FROZEN RECORD - one-time analysis, DOES NOT re-run against the current pipeline.
=============================================================================
This script compared the two time-exit rules that the project used to support:

    fixed10 : every trade held at most 10 trading days, then force-exit.
    hl2x    : every trade held at most ceil(2 * formation half-life) trading days.

It is the analysis that justified choosing the HALF-LIFE rule. The project is now
single-mode (half-life only), so the per-mode inputs this script reads
(out/model_ready_fixed10_*.csv and out/model_ready_hl2x_*.csv) NO LONGER EXIST and
the pipeline no longer produces them. The script is kept for provenance only.

The results it produced are preserved alongside it:
    out/data_analysis/deadline_comparison.csv   (the headline table)
    out/data_analysis/deadline_comparison.png   (the 6-panel figure)

To actually re-run this comparison you would need to re-introduce the fixed10
deadline into step 1 and regenerate both modes' model_ready files - intentionally
not wired up anymore. The code below is left exactly as it was when run.
=============================================================================

Same pairs, same entry (|z|>=2), same stop (|z|>=3), same revert (0.5), same costs.
The ONLY difference was the deadline rule, so any difference in results is attributable
to the deadline alone.

Reads (when the per-mode files still existed):
    out/phase1_pairs_<mode>.csv          per-pair summary incl. deadline_d
    out/model_ready_<mode>_causal.csv    one row per trade incl. net_pnl_usd, days_held, outcome, split
Writes:
    out/data_analysis/deadline_comparison.csv   tidy side-by-side table
    out/data_analysis/deadline_comparison.png   the visual
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = 'out/data_analysis'
os.makedirs(OUT_DIR, exist_ok=True)
MODES = ['fixed10', 'hl2x']

# Guard: the per-mode inputs were removed when the project went single-mode.
_required = [f'out/model_ready_{m}_causal.csv' for m in MODES]
if not all(os.path.exists(p) for p in _required):
    sys.exit(
        'compare_deadlines.py is a FROZEN RECORD and cannot re-run: the per-mode\n'
        'inputs (out/model_ready_fixed10_*.csv / out/model_ready_hl2x_*.csv) no longer\n'
        'exist because the pipeline is now half-life only. The preserved results are in\n'
        'out/data_analysis/deadline_comparison.csv and .png.'
    )


def load(mode):
    t = pd.read_csv(f'out/model_ready_{mode}_causal.csv')
    p = pd.read_csv(f'out/phase1_pairs_{mode}.csv')
    return t, p


data = {m: load(m) for m in MODES}

# ------------------------------------------------------------------ headline table
print('=' * 74)
print('HEADLINE: fixed10 vs hl2x  (same pairs, same entry/stop, only the deadline differs)')
print('=' * 74)
summary_rows = []
for m in MODES:
    t, p = data[m]
    for split in ['train', 'validation', 'all']:
        g = t if split == 'all' else t[t.split == split]
        summary_rows.append({
            'mode': m, 'split': split,
            'trades': len(g),
            'hit_rate': round(g.label.mean(), 4),
            'total_net_usd': round(g.net_pnl_usd.sum(), 2),
            'avg_net_usd': round(g.net_pnl_usd.mean(), 4),
            'median_days_held': round(g.days_held.median(), 1),
            'mean_days_held': round(g.days_held.mean(), 2),
            'revert_%': round(100 * (g.outcome == 'revert').mean(), 1),
            'stop_%': round(100 * (g.outcome == 'stop').mean(), 1),
            'timeexit_%': round(100 * (g.outcome == 'timeexit').mean(), 1),
        })
summary = pd.DataFrame(summary_rows)
summary.to_csv(f'{OUT_DIR}/deadline_comparison.csv', index=False)
with pd.option_context('display.width', 200, 'display.max_columns', 20):
    print(summary.to_string(index=False))

hl_pairs = data['hl2x'][1]
print('\nhl2x deadline length (trading days) across pairs:')
print(f'  min {hl_pairs.deadline_d.min()}, median {hl_pairs.deadline_d.median()}, '
      f'mean {hl_pairs.deadline_d.mean():.1f}, max {hl_pairs.deadline_d.max()}')
print('  (fixed10 is always 10 by definition)')

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle('fixed10 vs hl2x time-exit rule  -  same pairs/entry/stop, deadline is the only difference', fontsize=14)
colors = {'fixed10': '#e76f51', 'hl2x': '#2a9d8f'}
splits = ['train', 'validation']
xpos = np.arange(len(splits))
w = 0.38

ax0 = ax[0, 0]
for k, m in enumerate(MODES):
    vals = [summary[(summary['mode'] == m) & (summary.split == s)]['total_net_usd'].iloc[0] for s in splits]
    b = ax0.bar(xpos + (k - 0.5) * w, vals, w, label=m, color=colors[m])
    ax0.bar_label(b, fmt='%.0f', fontsize=8)
ax0.axhline(0, color='black', lw=0.8); ax0.set_xticks(xpos); ax0.set_xticklabels(splits)
ax0.set_ylabel('total net P/L ($)'); ax0.set_title('(1) Total P/L by split'); ax0.legend()

ax1 = ax[0, 1]
for k, m in enumerate(MODES):
    vals = [summary[(summary['mode'] == m) & (summary.split == s)]['hit_rate'].iloc[0] for s in splits]
    b = ax1.bar(xpos + (k - 0.5) * w, vals, w, label=m, color=colors[m])
    ax1.bar_label(b, fmt='%.3f', fontsize=8)
ax1.set_xticks(xpos); ax1.set_xticklabels(splits); ax1.set_ylabel('hit rate')
ax1.set_title('(2) Hit rate by split'); ax1.legend()

ax2 = ax[0, 2]
outs = ['revert', 'stop', 'timeexit']
xo = np.arange(len(outs))
for k, m in enumerate(MODES):
    row = summary[(summary['mode'] == m) & (summary.split == 'all')].iloc[0]
    vals = [row['revert_%'], row['stop_%'], row['timeexit_%']]
    b = ax2.bar(xo + (k - 0.5) * w, vals, w, label=m, color=colors[m])
    ax2.bar_label(b, fmt='%.0f%%', fontsize=8)
ax2.set_xticks(xo); ax2.set_xticklabels(outs); ax2.set_ylabel('% of trades')
ax2.set_title('(3) How trades end'); ax2.legend()

ax3 = ax[1, 0]
for m in MODES:
    t = data[m][0]
    ax3.hist(t.days_held, bins=range(0, int(t.days_held.max()) + 2), alpha=0.55,
             label=f'{m} (med {t.days_held.median():.0f}d)', color=colors[m])
ax3.set_xlabel('days held'); ax3.set_ylabel('trades'); ax3.set_title('(4) Holding period'); ax3.legend()

ax4 = ax[1, 1]
for m in MODES:
    t = data[m][0].copy()
    t['entry'] = pd.to_datetime(t['entry'])
    t = t.sort_values('entry')
    ax4.plot(t['entry'], t.net_pnl_usd.cumsum(), label=m, color=colors[m])
ax4.axhline(0, color='black', lw=0.8)
ax4.set_xlabel('entry date'); ax4.set_ylabel('cumulative net P/L ($)')
ax4.set_title('(5) Cumulative P/L (all trades)'); ax4.legend()

ax5 = ax[1, 2]
years = sorted(data['fixed10'][0].cycle.unique())
xy = np.arange(len(years))
for k, m in enumerate(MODES):
    t = data[m][0]
    vals = [t[t.cycle == c].net_pnl_usd.sum() for c in years]
    ax5.bar(xy + (k - 0.5) * w, vals, w, label=m, color=colors[m])
ax5.axhline(0, color='black', lw=0.8); ax5.set_xticks(xy)
ax5.set_xticklabels([c.replace('T', '') for c in years], rotation=45)
ax5.set_ylabel('total net P/L ($)'); ax5.set_title('(6) P/L per trading year'); ax5.legend()

plt.tight_layout(rect=[0, 0, 1, 0.97])
png = f'{OUT_DIR}/deadline_comparison.png'
plt.savefig(png, dpi=120)
print(f'\nsaved table -> {OUT_DIR}/deadline_comparison.csv')
print(f'saved plot  -> {png}')
