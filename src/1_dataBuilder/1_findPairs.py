"""
STEP 1 - Find stock pairs and simulate trades, then label each trade.

Usage (run from the project root):
    python src/01_make_trades.py

Reads : inputs/sp500.csv                 S&P 500 list with GICS sub-industry (survivorship bias: today's members)
        inputs/sp500_px_dev_to_2025.csv  daily adjusted closes 2016-01-04 .. 2025-12-31 (no 2026 data)
Writes: out/phase1_eg_all.csv            every pair that was tested (Engle-Granger p-values, correlation)
        out/phase1_pairs.csv             pairs that passed every filter, with hedge ratio, half-life, counts
        out/phase1_trades.csv            one row per simulated trade, with the 0/1 label

THE BIG PICTURE (one "cycle" per year, 2016..2024 formation -> 2017..2025 trading):
  1. FORMATION year Y  (Jan-Dec Y): pick pairs using ONLY that year's prices.
  2. Freeze each pair's hedge ratio, spread mean and spread sd from year Y.
  3. TRADING year Y+1 (Jan-Dec Y+1): walk through days, enter when the spread is stretched, exit by rule.
  4. LABEL each trade 1 if it reverted in time AND the gain beat trading costs, else 0.
"""
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.api import coint, adfuller
from statsmodels.stats.multitest import multipletests

# ------------------------------------------------------------------ settings
BH_ALPHA = 0.05            # Benjamini-Hochberg flag only (reported, NOT used to drop pairs)
RAW_P = 0.05               # Engle-Granger p must be < 0.05 in BOTH directions to keep a pair
EG_MAXLAG = 1
ENTRY_Z, STOP_Z, REVERT_Z = 2.0, 3.0, 0.5   # enter if 2<=|z|<3; stop if |z|>=3; "reverted" if z back to <=0.5
COST_RATE = 0.001          # 0.1% of each leg's cash, charged at entry AND at exit
CORR_MIN = 0.7             # pair log-price correlation in formation year must be >= 0.7
HALFLIFE_RANGE = (3, 60)   # keep only pairs whose spread half-life is 3..60 days
MIN_SPREAD_SD_PCT = 0.006  # spread sd must be >= 0.6% of the y-stock's mean price (else costs swamp it)

# (cycle name, formation start, formation end, trading start, trading end)
CYCLES = [('T%d' % (Y + 1), '%d-01-01' % Y, '%d-12-31' % Y, '%d-01-01' % (Y + 1), '%d-12-31' % (Y + 1))
          for Y in range(2016, 2025)]

# ------------------------------------------------------------------ load + safety
sp500 = pd.read_csv('inputs/sp500.csv')
px = pd.read_csv('inputs/sp500_px_dev_to_2025.csv', index_col=0, parse_dates=True)
assert px.index.max() <= pd.Timestamp('2025-12-31'), 'development code must never read 2026 prices'
assert all(pd.Timestamp(c[4]) <= pd.Timestamp('2025-12-31') for c in CYCLES)


# ------------------------------------------------------------------ small helpers
def halflife(spread):
    """Half-life of mean reversion (days). Regress the daily change of the spread on its
    de-meaned previous level: change = b * level. If -1 < b < 0 the spread pulls back toward its
    mean and the half-life is -ln(2)/ln(1+b). Otherwise it does not mean-revert -> infinity."""
    level = spread.iloc[:-1].values - spread.iloc[:-1].values.mean()
    change = np.diff(spread.values)
    b = (level * change).sum() / (level * level).sum()
    return -np.log(2) / np.log(1 + b) if 0 < 1 + b < 1 else np.inf


def adf_p(series):
    """Augmented Dickey-Fuller p-value (diagnostic columns only, not used as a filter)."""
    return adfuller(series.dropna(), maxlag=1, regression='c', autolag=None, result_object=False)[1]


def simulate(pc, y, x, h, mu, sd, n_days):
    """Walk the trading year for ONE pair and return its trades.

    pc : dataframe holding only this pair's two price series for the trading year
    h, mu, sd : hedge ratio, spread mean, spread sd, all frozen from the FORMATION year
    n_days : deadline in trading days = ceil(2 x formation half-life)

    spread = y - h*x ;  z = (spread - mu) / sd   (how many formation-sd's from normal)
    Rules, day by day (i = today):
      - if 2 <= |z| < 3 -> ENTER at today's close (side = sign of z: +1 = spread too high, short it).
        If there are not n_days left in the year, record 'purged-incomplete' and stop (label None).
      - look at the next n_days days j:
            side*z >= 3   -> 'stop'     (it got worse)   exit that day
            side*z <= 0.5 -> 'revert'   (it came back)   exit that day
            otherwise after n_days -> 'timeexit' at the deadline
      - after exiting, resume scanning the day AFTER the exit (no overlapping trades per pair).
    Money: gain = side*(z_entry - z_exit)*sd, in dollars per position of 1 share y and h shares x.
           cost = 0.1% * (gross cash at entry + gross cash at exit)
    LABEL = 1 only if outcome == 'revert' AND gain > cost.
    """
    z = ((pc[y] - h * pc[x]) - mu) / sd
    zv, idx, i, trades = z.values, z.index, 0, []
    while i < len(zv) - 1:
        if ENTRY_Z <= abs(zv[i]) < STOP_Z:
            side = np.sign(zv[i])
            entry_i = i
            if i + n_days > len(zv) - 1:          # deadline would run past the end of the year
                trades.append({'entry': str(idx[i].date()), 'z': round(float(zv[i]), 2),
                               'outcome': 'purged-incomplete', 'label': None})
                break
            outcome, exit_i = 'timeexit', i + n_days
            for j in range(i + 1, i + n_days + 1):
                if side * zv[j] >= STOP_Z:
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
            trades.append({'entry': str(idx[entry_i].date()), 'z': round(float(zv[i]), 2),
                           'exit': str(idx[exit_i].date()), 'exit_z': round(float(zv[exit_i]), 2),
                           'outcome': outcome, 'label': label})
            i = exit_i + 1
        else:
            i += 1
    return trades


# ------------------------------------------------------------------ main loop over yearly cycles
eg_rows, pair_rows, trade_rows = [], [], []
for cyc, form_start, form_end, trade_start, trade_end in CYCLES:

    # ---- (a) CLEAN the formation-year prices
    # keep only tickers with >=99% non-missing prices in THIS formation year, forward-fill small
    # gaps, then drop any leftover empty dates. (Eligibility looks at the formation year only,
    # so a later year's missing data can never exclude a stock.)
    fw = px.loc[form_start:form_end]
    fw = fw[fw.columns[fw.notna().mean() >= 0.99]]
    f = fw.ffill().dropna()
    C = np.log(f).corr()                      # correlation of LOG prices over the formation year

    # ---- (b) CANDIDATES: pairs within the same GICS sub-industry with corr >= 0.7,
    #          then Engle-Granger cointegration test in both directions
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
                    tested.append((a, b, sub, C.loc[a, b], p1, p2))
    if not tested:
        continue

    # Benjamini-Hochberg multiple-testing flag (just recorded as a column, not a gate)
    rej, _, _, _ = multipletests([max(t[4], t[5]) for t in tested], alpha=BH_ALPHA, method='fdr_bh')

    for (a, b, sub, corr, p1, p2), bh_ok in zip(tested, rej):
        eg_rows.append({'cycle': cyc, 'a': a, 'b': b, 'sub_industry': sub,
                        'corr': round(corr, 4), 'p_ab': round(p1, 6), 'p_ba': round(p2, 6),
                        'bh_survives': bool(bh_ok)})

        # ---- (c) FILTERS: uncorrected p<0.05 both directions, positive hedge,
        #          half-life 3..60 days, spread not too tiny
        if not (p1 < RAW_P and p2 < RAW_P):
            continue
        y, x = (a, b) if p1 <= p2 else (b, a)             # y = dependent leg (lower p-value)
        h = float(np.polyfit(f[x], f[y], 1)[0])           # hedge ratio = OLS slope of y on x
        if h <= 0:
            continue
        spread_f = f[y] - h * f[x]
        hl = float(halflife(spread_f))
        if not (HALFLIFE_RANGE[0] <= hl <= HALFLIFE_RANGE[1]):
            continue
        mu, sd = float(spread_f.mean()), float(spread_f.std())   # FROZEN for the trading year
        if sd / f[y].mean() < MIN_SPREAD_SD_PCT:
            continue
        # diagnostic p-values with automatic lag choice (reported only)
        _, p1a, _ = coint(f[y], f[x], trend='c', autolag='aic')
        _, p2a, _ = coint(f[x], f[y], trend='c', autolag='aic')

        # ---- (d) SIMULATE the next calendar year with the frozen numbers
        #          deadline = ceil(2 x formation half-life) trading days
        pc = px.loc[trade_start:trade_end, [y, x]].ffill().dropna()   # only this pair's 2 series
        deadline = int(np.ceil(2 * hl))
        trades = simulate(pc, y, x, h, mu, sd, deadline)
        done = [t for t in trades if t['outcome'] != 'purged-incomplete']

        pair_rows.append({'cycle': cyc, 'pair': f'{y}/{x}', 'y': y, 'x': x, 'sub_industry': sub,
                          'p_maxlag1': round(max(p1, p2), 6), 'p_aic': round(max(p1a, p2a), 6),
                          'adf_y_level': round(float(adf_p(f[y])), 3), 'adf_y_diff': round(float(adf_p(f[y].diff())), 3),
                          'adf_x_level': round(float(adf_p(f[x])), 3), 'adf_x_diff': round(float(adf_p(f[x].diff())), 3),
                          'hedge': round(h, 4), 'halflife_d': round(hl, 1),
                          'deadline_d': deadline,
                          'spread_sd_pct': round(100 * sd / f[y].mean(), 2),
                          'setups': len(done),
                          'profitable': sum(t['label'] for t in done),
                          'stopped': sum(t['outcome'] == 'stop' for t in done),
                          'timeexit': sum(t['outcome'] == 'timeexit' for t in done),
                          'purged': len(trades) - len(done)})
        for t in done:
            trade_rows.append({'cycle': cyc, 'pair': f'{y}/{x}', **t})

# ------------------------------------------------------------------ write files
os.makedirs('out', exist_ok=True)
EG_COLS = ['cycle', 'a', 'b', 'sub_industry', 'corr', 'p_ab', 'p_ba', 'bh_survives']
PAIR_COLS = ['cycle', 'pair', 'y', 'x', 'sub_industry', 'p_maxlag1', 'p_aic', 'adf_y_level', 'adf_y_diff',
             'adf_x_level', 'adf_x_diff', 'hedge', 'halflife_d', 'deadline_d', 'spread_sd_pct', 'setups',
             'profitable', 'stopped', 'timeexit', 'purged']
TRADE_COLS = ['cycle', 'pair', 'entry', 'z', 'exit', 'exit_z', 'outcome', 'label']
pd.DataFrame(eg_rows, columns=EG_COLS).to_csv('out/phase1_eg_all.csv', index=False)
pd.DataFrame(pair_rows, columns=PAIR_COLS).to_csv('out/phase1_pairs.csv', index=False)
trades_df = pd.DataFrame(trade_rows, columns=TRADE_COLS)
trades_df.to_csv('out/phase1_trades.csv', index=False)
print(f'labeled trades: {len(trades_df)} | positives: {int(trades_df.label.sum())} '
      f'| hit rate: {trades_df.label.mean():.4f}')
