"""
VISUALIZE the threshold sweep (out/data_analysis/threshold_sweep.csv -> .png).

Run after sweep_thresholds.py:
    python src/data_analysis/plot_sweep.py

Six panels:
  row 1  heatmaps of HIT RATE   : train | validation            (entry floor x stop ceiling)
  row 2  heatmaps of TOTAL P/L  : train | validation
  row 3  line plots             : hit rate vs entry floor | total P/L vs stop ceiling
The current rule (entry 2.0 / stop 3.0) is boxed in the heatmaps for reference.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT_DIR = 'out/data_analysis'
CSV = f'{OUT_DIR}/threshold_sweep.csv'
if not os.path.exists(CSV):
    raise SystemExit(f'{CSV} not found - run src/data_analysis/sweep_thresholds.py first')

df = pd.read_csv(CSV)
entries = sorted(df.entry_z.unique())
stops = sorted(df.stop_z.unique())


def grid(split, value):
    """entry floor (rows) x stop ceiling (cols) matrix of `value`."""
    p = df[df.split == split].pivot(index='entry_z', columns='stop_z', values=value)
    return p.reindex(index=entries, columns=stops)


def box_baseline(ax):
    """Outline the current rule entry=2.0 / stop=3.0 if present in the grid."""
    if 2.0 in entries and 3.0 in stops:
        r, c = entries.index(2.0), stops.index(3.0)
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor='black', lw=2.5))


def draw_heat(ax, mat, title, fmt, cmap):
    data = mat.values.astype(float)
    im = ax.imshow(data, cmap=cmap, aspect='auto')
    ax.set_xticks(range(len(stops))); ax.set_xticklabels(stops)
    ax.set_yticks(range(len(entries))); ax.set_yticklabels(entries)
    ax.set_xlabel('stop ceiling (|z|)'); ax.set_ylabel('entry floor (|z|)')
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                # choose readable text colour against the cell
                lo, hi = np.nanmin(data), np.nanmax(data)
                norm = (v - lo) / (hi - lo + 1e-9)
                ax.text(j, i, fmt.format(v), ha='center', va='center',
                        color='white' if norm < 0.4 else 'black', fontsize=9)
    box_baseline(ax)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


fig, axes = plt.subplots(3, 2, figsize=(15, 16))
fig.suptitle('Pairs-trading threshold sweep   -   black box = current rule (entry 2.0 / stop 3.0)',
             fontsize=14, y=0.995)

# row 1: hit rate
draw_heat(axes[0, 0], grid('train', 'hit_rate'), 'HIT RATE - train (2017-2024)', '{:.1%}', 'YlGn')
draw_heat(axes[0, 1], grid('validation', 'hit_rate'), 'HIT RATE - validation (2025)', '{:.1%}', 'YlGn')

# row 2: total P/L  (diverging colormap centred at 0)
pl_tr, pl_va = grid('train', 'total_net'), grid('validation', 'total_net')
vmax = np.nanmax(np.abs(np.concatenate([pl_tr.values.ravel(), pl_va.values.ravel()])))
for ax, mat, ttl in [(axes[1, 0], pl_tr, 'TOTAL P/L $ - train (2017-2024)'),
                     (axes[1, 1], pl_va, 'TOTAL P/L $ - validation (2025)')]:
    data = mat.values.astype(float)
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(stops))); ax.set_xticklabels(stops)
    ax.set_yticks(range(len(entries))); ax.set_yticklabels(entries)
    ax.set_xlabel('stop ceiling (|z|)'); ax.set_ylabel('entry floor (|z|)'); ax.set_title(ttl)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f'{data[i, j]:.0f}', ha='center', va='center', fontsize=9, color='black')
    box_baseline(ax)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# row 3a: hit rate vs entry floor (one line per stop), train solid / validation dashed
axL = axes[2, 0]
colors = plt.cm.viridis(np.linspace(0, 0.85, len(stops)))
for stop, col in zip(stops, colors):
    tr = df[(df.split == 'train') & (df.stop_z == stop)].sort_values('entry_z')
    va = df[(df.split == 'validation') & (df.stop_z == stop)].sort_values('entry_z')
    axL.plot(tr.entry_z, tr.hit_rate, '-o', color=col, label=f'stop {stop} (train)')
    axL.plot(va.entry_z, va.hit_rate, '--s', color=col, alpha=0.7, label=f'stop {stop} (val)')
axL.set_xlabel('entry floor (|z|)'); axL.set_ylabel('hit rate')
axL.set_title('Hit rate rises as entry floor drops (solid=train, dashed=validation)')
axL.grid(True, alpha=0.3); axL.legend(fontsize=7, ncol=2)

# row 3b: total P/L vs stop ceiling (one line per entry floor)
axR = axes[2, 1]
colors2 = plt.cm.plasma(np.linspace(0, 0.85, len(entries)))
for ent, col in zip(entries, colors2):
    tr = df[(df.split == 'train') & (df.entry_z == ent)].sort_values('stop_z')
    va = df[(df.split == 'validation') & (df.entry_z == ent)].sort_values('stop_z')
    axR.plot(tr.stop_z, tr.total_net, '-o', color=col, label=f'entry {ent} (train)')
    axR.plot(va.stop_z, va.total_net, '--s', color=col, alpha=0.7, label=f'entry {ent} (val)')
axR.axhline(0, color='black', lw=0.8)
axR.set_xlabel('stop ceiling (|z|)'); axR.set_ylabel('total net P/L ($)')
axR.set_title('P/L vs stop ceiling: train stays negative, validation turns positive')
axR.grid(True, alpha=0.3); axR.legend(fontsize=7, ncol=2)

plt.tight_layout(rect=[0, 0, 1, 0.985])
os.makedirs(OUT_DIR, exist_ok=True)
out_png = f'{OUT_DIR}/threshold_sweep.png'
plt.savefig(out_png, dpi=120)
print(f'saved -> {out_png}')
