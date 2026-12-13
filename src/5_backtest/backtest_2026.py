"""
=============================================================================
SEALED 2026 BACKTEST - the single, final, one-shot out-of-sample test.
=============================================================================
This is the ONLY script that reads the sealed 2026 price file. It was never touched
during model development. We run it once and report whatever it gives - no re-tuning.

Question: does the ML filter (GBT) beat NAIVE pairs trading (take every statistically
triggered trade) on data neither the model nor the researcher optimized against?

Design (all frozen before reading 2026):
  * Model          : GBT tuned (lr=0.1, depth=4, min_samples_leaf=20, class-weighted),
                     trained on ALL dev data (2017-2025 trades).
  * Features       : 13 pair-intrinsic features. VIX and sector-ETF momentum are EXCLUDED
                     because frozen 2026 market-context data does not exist; both had
                     near-zero importance in validation, so the impact is minimal.
  * Selection rule : take the top 30% most-confident 2026 trades (K frozen from the dev
                     economic analysis, NOT chosen on 2026).
  * Pairs for 2026 : selected on 2025 formation data using the identical filters as the
                     dev pipeline (same GICS sub-industry, corr>=0.7, EG p<0.05 both ways,
                     hedge>0, half-life 3-60d, spread sd>=0.6%).
  * 2026 is partial (Jan 2 - Nov 11, the freeze date), reported as year-to-date.

Output: out/model_analysis/backtest_2026/
  backtest_timeline.png        every 2026 trigger, coloured taken (ML) vs filtered
  backtest_pnl_curve.png       cumulative P/L: naive vs ML-filtered
  backtest_summary.csv         trades / hit rate / P/L for naive vs ML

Run from the project root:  python src/backtest_2026.py
=============================================================================
"""
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.api import coint
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'out/model_analysis/backtest_2026'
os.makedirs(OUT, exist_ok=True)

# ---- settings frozen from the dev pipeline ----
ENTRY_Z, STOP_Z, REVERT_Z = 2.0, 3.0, 0.5
COST_RATE, CORR_MIN, EG_MAXLAG = 0.001, 0.7, 1
RAW_P, HALFLIFE_RANGE, MIN_SPREAD_SD_PCT = 0.05, (3, 60), 0.006
RSI_N, ZVOL_N = 14, 20
SELECT_K = 0.30                 # frozen from dev economic analysis
# the 13 features available for 2026 (VIX + sector momentum excluded - no frozen 2026 data)
FEATURES_13 = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'z_vol_20d',
               'halflife_d', 'eg_p_maxlag1', 'eg_p_aic', 'hedge', 'formation_corr', 'spread_sd_pct']

# ---- prices: dev (to 2025) + the SEALED 2026 file, concatenated ----
px_dev = pd.read_csv('inputs/sp500_px_dev_to_2025.csv', index_col=0, parse_dates=True)
px_2026 = pd.read_csv('ai_initialExploration/sp500_px_2026_SEALED.csv', index_col=0, parse_dates=True)
common = [c for c in px_dev.columns if c in px_2026.columns]
px = pd.concat([px_dev[common], px_2026[common]])
px = px[~px.index.duplicated(keep='first')].sort_index()
sp500 = pd.read_csv('inputs/sp500.csv')
print(f'prices through {px.index.max().date()} (2026 partial year-to-date)')


def halflife(sp):
    lvl = sp.iloc[:-1].values - sp.iloc[:-1].values.mean()
    chg = np.diff(sp.values)
    b = (lvl * chg).sum() / (lvl * lvl).sum()
    return -np.log(2) / np.log(1 + b) if 0 < 1 + b < 1 else np.inf


def rsi_wilder(s, n=RSI_N):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def simulate(pc, y, x, h, mu, sd, n_days):
    """Identical trade walk to 01_make_trades.py. Returns trades with outcome/label + entry z-context."""
    z = ((pc[y] - h * pc[x]) - mu) / sd
    zv, idx, i, trades = z.values, z.index, 0, []
    while i < len(zv) - 1:
        if ENTRY_Z <= abs(zv[i]) < STOP_Z:
            side = np.sign(zv[i]); entry_i = i
            if i + n_days > len(zv) - 1:
                break
            outcome, exit_i = 'timeexit', i + n_days
            for j in range(i + 1, i + n_days + 1):
                if side * zv[j] >= STOP_Z:
                    outcome, exit_i = 'stop', j; break
                if side * zv[j] <= REVERT_Z:
                    outcome, exit_i = 'revert', j; break
            cap_in = pc[y].iloc[entry_i] + h * pc[x].iloc[entry_i]
            cap_out = pc[y].iloc[exit_i] + h * pc[x].iloc[exit_i]
            gain = side * (zv[entry_i] - zv[exit_i]) * sd
            cost = COST_RATE * (cap_in + cap_out)
            label = int(outcome == 'revert' and gain > cost)
            trades.append({'entry': idx[entry_i], 'exit': idx[exit_i], 'entry_i': entry_i, 'exit_i': exit_i,
                           'outcome': outcome, 'label': label, 'net_pnl_usd': gain - cost})
            i = exit_i + 1
        else:
            i += 1
    return trades, z


# ============================================================ build 2026 trades + features
# pairs selected on 2025 formation, traded over 2026 (partial)
form_s, form_e, trade_s, trade_e = '2025-01-01', '2025-12-31', '2026-01-01', '2026-12-31'
fw = px.loc[form_s:form_e]
fw = fw[fw.columns[fw.notna().mean() >= 0.99]]
f_all = fw.ffill().dropna()
C = np.log(f_all).corr()

rows = []
for sub, grp in sp500.groupby('GICS Sub-Industry'):
    tk = [t for t in grp['Symbol'] if t in f_all.columns]
    for a_i in range(len(tk)):
        for b_i in range(a_i + 1, len(tk)):
            a, b = tk[a_i], tk[b_i]
            if C.loc[a, b] < CORR_MIN:
                continue
            try:
                _, p1, _ = coint(f_all[a], f_all[b], trend='c', maxlag=EG_MAXLAG, autolag=None)
                _, p2, _ = coint(f_all[b], f_all[a], trend='c', maxlag=EG_MAXLAG, autolag=None)
            except Exception:
                continue
            if not (p1 < RAW_P and p2 < RAW_P):
                continue
            y, x = (a, b) if p1 <= p2 else (b, a)
            h = float(np.polyfit(f_all[x], f_all[y], 1)[0])
            if h <= 0:
                continue
            spr_f = f_all[y] - h * f_all[x]
            hl = float(halflife(spr_f))
            if not (HALFLIFE_RANGE[0] <= hl <= HALFLIFE_RANGE[1]):
                continue
            mu, sd = float(spr_f.mean()), float(spr_f.std())
            if sd / f_all[y].mean() < MIN_SPREAD_SD_PCT:
                continue
            _, p1a, _ = coint(f_all[y], f_all[x], trend='c', autolag='aic')
            _, p2a, _ = coint(f_all[x], f_all[y], trend='c', autolag='aic')
            corr = C.loc[y, x]

            # full history up to end of trading window for rolling features
            pc_hist = px.loc[:trade_e, [y, x]].ffill().dropna()
            spr_hist = pc_hist[y] - h * pc_hist[x]
            z_hist = (spr_hist - mu) / sd
            rsi_hist = rsi_wilder(spr_hist)
            zvol_hist = z_hist.rolling(ZVOL_N).std()

            pc_trade = px.loc[trade_s:trade_e, [y, x]].ffill().dropna()
            deadline = int(np.ceil(2 * hl))
            trades, _ = simulate(pc_trade, y, x, h, mu, sd, deadline)
            for t in trades:
                ed = t['entry']
                loc = z_hist.index.get_loc(ed)
                rows.append({
                    'pair': f'{y}/{x}', 'entry': ed, 'exit': t['exit'],
                    'outcome': t['outcome'], 'label': t['label'], 'net_pnl_usd': t['net_pnl_usd'],
                    'entry_z': round(float(z_hist.iloc[loc]), 4),
                    'abs_z': round(abs(float(z_hist.iloc[loc])), 4),
                    'side': int(np.sign(z_hist.iloc[loc])),
                    'z_vel_1d': round(float(z_hist.iloc[loc] - z_hist.iloc[loc - 1]), 4) if loc >= 1 else np.nan,
                    'z_vel_5d': round(float(z_hist.iloc[loc] - z_hist.iloc[loc - 5]), 4) if loc >= 5 else np.nan,
                    'spread_rsi_14': round(float(rsi_hist.iloc[loc]), 2),
                    'z_vol_20d': round(float(zvol_hist.iloc[loc]), 4),
                    'halflife_d': round(hl, 1), 'eg_p_maxlag1': round(max(p1, p2), 6),
                    'eg_p_aic': round(max(p1a, p2a), 6), 'hedge': round(h, 4),
                    'formation_corr': round(corr, 4),
                    'spread_sd_pct': round(100 * sd / f_all[y].mean(), 2)})

bt = pd.DataFrame(rows).sort_values('entry').reset_index(drop=True)
print(f'2026 statistically-triggered trades: {len(bt)}  (winners {bt.label.sum()}, '
      f'base rate {bt.label.mean():.3f})')

# ============================================================ train GBT on dev data (13 features)
dev = pd.read_csv('out/model_ready_causal.csv')
gbt = HistGradientBoostingClassifier(loss='log_loss', class_weight='balanced',
                                     learning_rate=0.1, max_depth=4, max_iter=500,
                                     min_samples_leaf=20, l2_regularization=1.0,
                                     early_stopping=True, validation_fraction=0.15,
                                     n_iter_no_change=20, random_state=42)
gbt.fit(dev[FEATURES_13], dev['label'])
bt['p'] = gbt.predict_proba(bt[FEATURES_13])[:, 1]

# ============================================================ naive vs ML-filtered
n_take = max(1, int(round(SELECT_K * len(bt))))
# take the n_take highest-probability trades. Keep original indices so 'taken' maps back
# to the right rows (do NOT reset_index here - that was a bug that selected the first
# chronological rows instead of the highest-probability ones).
taken_idx = bt.sort_values('p', ascending=False).head(n_take).index
taken = bt.loc[taken_idx]
bt['taken'] = bt.index.isin(taken_idx)

summary = pd.DataFrame([
    {'strategy': 'naive (all triggers)', 'trades': len(bt), 'hit_rate': round(bt.label.mean(), 4),
     'total_pnl': round(bt.net_pnl_usd.sum(), 2), 'avg_pnl': round(bt.net_pnl_usd.mean(), 4)},
    {'strategy': f'ML-filtered (top {int(SELECT_K*100)}%)', 'trades': len(taken),
     'hit_rate': round(taken.label.mean(), 4), 'total_pnl': round(taken.net_pnl_usd.sum(), 2),
     'avg_pnl': round(taken.net_pnl_usd.mean(), 4)},
])
summary.to_csv(f'{OUT}/backtest_summary.csv', index=False)
print('\n' + '=' * 60)
print('SEALED 2026 BACKTEST RESULT')
print('=' * 60)
print(summary.to_string(index=False))

# ---- VISUAL 1: timeline of triggers, taken vs filtered ----
fig, ax = plt.subplots(figsize=(14, 5))
filt = bt[~bt.taken]; took = bt[bt.taken]
ax.scatter(filt.entry, filt.net_pnl_usd, s=25, c='#b0b0b0', label='filtered out (naive-only)', alpha=0.6)
ax.scatter(took.entry, took.net_pnl_usd, s=40, c=np.where(took.label == 1, '#2a9d8f', '#e76f51'),
           edgecolor='black', linewidth=0.4, label='taken by ML (green=win, red=loss)')
ax.axhline(0, color='black', lw=0.8)
ax.set_xlabel('2026 entry date'); ax.set_ylabel('trade net P/L ($)')
ax.set_title('2026 trade timeline: statistical triggers vs ML-selected trades')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/backtest_timeline.png', dpi=120)
plt.close(fig)

# ---- VISUAL 2: cumulative P/L over 2026, naive vs ML ----
naive_curve = bt.sort_values('entry').copy()
naive_curve['cum'] = naive_curve['net_pnl_usd'].cumsum()
ml_curve = bt[bt.taken].sort_values('entry').copy()
ml_curve['cum'] = ml_curve['net_pnl_usd'].cumsum()
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(naive_curve.entry, naive_curve.cum, color='#e76f51', label='naive: take every trigger')
ax.plot(ml_curve.entry, ml_curve.cum, color='#2a9d8f', label=f'ML-filtered: top {int(SELECT_K*100)}%')
ax.axhline(0, color='black', lw=0.8)
ax.set_xlabel('2026 date'); ax.set_ylabel('cumulative net P/L ($)')
ax.set_title('Cumulative P/L over 2026 (year-to-date): naive vs ML-filtered')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/backtest_pnl_curve.png', dpi=120)
plt.close(fig)
print(f'\nsaved -> {OUT}/')
