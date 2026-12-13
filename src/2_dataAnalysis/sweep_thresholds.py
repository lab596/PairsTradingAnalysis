"""
HONEST PARAMETER SWEEP - re-simulate trades under different entry/stop z-thresholds
and judge each combo on TRAIN (2017-2024) vs VALIDATION (2025) separately.

What is held fixed (identical to 01_make_trades.py):
  pair selection (same GICS sub-industry, corr>=0.7, EG p<0.05 both ways, hedge>0,
  half-life 3-60d, spread sd>=0.6% of price), the frozen formation hedge/mean/sd,
  the revert level (0.5), costs (0.1%/leg in+out), and the deadline rule per mode.
  ONLY the entry floor and the stop ceiling change.

Anti-curve-fit guard:
  Every combo is scored on train AND validation. A combo that only shines on train
  is overfitting. 2025 (validation) is reported but you should NOT pick a combo by
  maximizing validation - that just launders the overfit. Pick on train, then CHECK
  it survives on validation.

Deadline rule is HALF-LIFE only (ceil(2 x formation half-life)), matching 01_make_trades.py.

Run from the project root (needs inputs/, ~1-2 min because pairs are selected once):
    python src/data_analysis/sweep_thresholds.py
Writes: out/data_analysis/threshold_sweep.csv  (every combo, train and validation rows)
"""
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.api import coint

# ---- fixed settings (same as 01_make_trades.py) ----
RAW_P, EG_MAXLAG = 0.05, 1
REVERT_Z = 0.5                 # revert level is NOT swept here (kept at the original 0.5)
COST_RATE, CORR_MIN = 0.001, 0.7
HALFLIFE_RANGE, MIN_SPREAD_SD_PCT = (3, 60), 0.006
CYCLES = [('T%d' % (Y + 1), '%d-01-01' % Y, '%d-12-31' % Y, '%d-01-01' % (Y + 1), '%d-12-31' % (Y + 1))
          for Y in range(2016, 2025)]

# ---- the grid to sweep ----
ENTRY_GRID = [1.5, 1.75, 2.0, 2.25, 2.5]      # entry floor (|z| must be >= this to enter)
STOP_GRID = [2.5, 3.0, 3.5, 4.0]              # stop ceiling (|z| >= this -> stop out)
# only combos with entry < stop make sense

px = pd.read_csv('inputs/sp500_px_dev_to_2025.csv', index_col=0, parse_dates=True)
sp500 = pd.read_csv('inputs/sp500.csv')
assert px.index.max() <= pd.Timestamp('2025-12-31')


def halflife(spread):
    level = spread.iloc[:-1].values - spread.iloc[:-1].values.mean()
    change = np.diff(spread.values)
    b = (level * change).sum() / (level * level).sum()
    return -np.log(2) / np.log(1 + b) if 0 < 1 + b < 1 else np.inf


def simulate(pc, y, x, h, mu, sd, n_days, entry_z, stop_z):
    """Same trade walk as step 1, but entry_z / stop_z are parameters.
    Returns list of dicts with outcome, label, and net P/L."""
    z = ((pc[y] - h * pc[x]) - mu) / sd
    zv, i, trades = z.values, 0, []
    while i < len(zv) - 1:
        if entry_z <= abs(zv[i]) < stop_z:
            side = np.sign(zv[i])
            entry_i = i
            if i + n_days > len(zv) - 1:
                break                              # remaining entries even closer to boundary -> purge
            outcome, exit_i = 'timeexit', i + n_days
            for j in range(i + 1, i + n_days + 1):
                if side * zv[j] >= stop_z:
                    outcome, exit_i = 'stop', j
                    break
                if side * zv[j] <= REVERT_Z:
                    outcome, exit_i = 'revert', j
                    break
            cap_in = pc[y].iloc[entry_i] + h * pc[x].iloc[entry_i]
            cap_out = pc[y].iloc[exit_i] + h * pc[x].iloc[exit_i]
            gain = side * (zv[entry_i] - zv[exit_i]) * sd
            cost = COST_RATE * (cap_in + cap_out)
            label = int(outcome == 'revert' and gain > cost)
            trades.append({'outcome': outcome, 'label': label, 'net': gain - cost})
            i = exit_i + 1
        else:
            i += 1
    return trades


# ============================================================ PHASE 1: select pairs ONCE
# Pair selection does not depend on entry/stop z, so we do it a single time and cache
# each surviving pair's frozen calibration + its trading-year price slice.
print('selecting pairs once (this is the slow part)...')
cached = []   # (cycle, y, x, h, mu, sd, pc, deadline)
for cyc, fs, fe, ts, te in CYCLES:
    fw = px.loc[fs:fe]
    fw = fw[fw.columns[fw.notna().mean() >= 0.99]]
    f = fw.ffill().dropna()
    C = np.log(f).corr()
    tested = []
    for sub, grp in sp500.groupby('GICS Sub-Industry'):
        tk = [t for t in grp['Symbol'] if t in f.columns]
        for i in range(len(tk)):
            for j in range(i + 1, len(tk)):
                if C.loc[tk[i], tk[j]] >= CORR_MIN:
                    a, b = tk[i], tk[j]
                    try:
                        _, p1, _ = coint(f[a], f[b], trend='c', maxlag=EG_MAXLAG, autolag=None)
                        _, p2, _ = coint(f[b], f[a], trend='c', maxlag=EG_MAXLAG, autolag=None)
                    except Exception:
                        continue
                    tested.append((a, b, p1, p2))
    for a, b, p1, p2 in tested:
        if not (p1 < RAW_P and p2 < RAW_P):
            continue
        y, x = (a, b) if p1 <= p2 else (b, a)
        h = float(np.polyfit(f[x], f[y], 1)[0])
        if h <= 0:
            continue
        spread_f = f[y] - h * f[x]
        hl = float(halflife(spread_f))
        if not (HALFLIFE_RANGE[0] <= hl <= HALFLIFE_RANGE[1]):
            continue
        mu, sd = float(spread_f.mean()), float(spread_f.std())
        if sd / f[y].mean() < MIN_SPREAD_SD_PCT:
            continue
        pc = px.loc[ts:te, [y, x]].ffill().dropna()
        deadline = int(np.ceil(2 * hl))
        cached.append((cyc, y, x, h, mu, sd, pc, deadline))
print(f'  selected {len(cached)} pair-cycles (same for every threshold combo)')


# ============================================================ PHASE 2: sweep the cheap part
def split_of(cyc):
    return 'train' if cyc <= 'T2024' else 'validation'


rows = []
for entry_z in ENTRY_GRID:
    for stop_z in STOP_GRID:
        if entry_z >= stop_z:
            continue
        agg = {'train': [], 'validation': []}
        for cyc, y, x, h, mu, sd, pc, deadline in cached:
            for t in simulate(pc, y, x, h, mu, sd, deadline, entry_z, stop_z):
                agg[split_of(cyc)].append(t)
        for split, ts in agg.items():
            n = len(ts)
            if n == 0:
                rows.append({'entry_z': entry_z, 'stop_z': stop_z, 'split': split,
                             'trades': 0, 'hit_rate': np.nan, 'total_net': 0.0, 'avg_net': np.nan,
                             'reverts': 0, 'stops': 0, 'timeexits': 0})
                continue
            lab = np.array([t['label'] for t in ts])
            net = np.array([t['net'] for t in ts])
            out = [t['outcome'] for t in ts]
            rows.append({'entry_z': entry_z, 'stop_z': stop_z, 'split': split,
                         'trades': n, 'hit_rate': round(lab.mean(), 4),
                         'total_net': round(float(net.sum()), 2), 'avg_net': round(float(net.mean()), 4),
                         'reverts': out.count('revert'), 'stops': out.count('stop'),
                         'timeexits': out.count('timeexit')})

res = pd.DataFrame(rows)
OUT_DIR = 'out/data_analysis'
os.makedirs(OUT_DIR, exist_ok=True)
out_csv = f'{OUT_DIR}/threshold_sweep.csv'
res.to_csv(out_csv, index=False)

# ---- readable report: pivot hit rate and total P/L, train then validation ----
pd.set_option('display.width', 200)
for split in ('train', 'validation'):
    s = res[res.split == split]
    print(f'\n================= {split.upper()} =================')
    print('hit rate (rows = entry floor, cols = stop ceiling):')
    print(s.pivot(index='entry_z', columns='stop_z', values='hit_rate').to_string())
    print('\ntotal net P/L $ (rows = entry floor, cols = stop ceiling):')
    print(s.pivot(index='entry_z', columns='stop_z', values='total_net').to_string())
    print('\ntrade count:')
    print(s.pivot(index='entry_z', columns='stop_z', values='trades').to_string())

# ---- the baseline (what you ship now) for reference ----
base = res[(res.entry_z == 2.0) & (res.stop_z == 3.0)]
print('\n----- current baseline entry=2.0 / stop=3.0 -----')
print(base[['split', 'trades', 'hit_rate', 'total_net', 'avg_net']].to_string(index=False))

print(f'\nfull grid saved -> {out_csv}')
print('\nHOW TO READ THIS (anti-curve-fit):')
print(' * Pick the combo on the TRAIN tables (hit rate AND total P/L both matter).')
print(' * Then look up that SAME combo on the VALIDATION tables. If it still looks good,')
print('   the edge is more believable. If it only works on train, it is overfit.')
print(' * More trades = more reliable; a great hit rate on 20 trades is noise.')
print(' * REVERT_Z (0.5) and all pair-selection filters were held fixed here.')
