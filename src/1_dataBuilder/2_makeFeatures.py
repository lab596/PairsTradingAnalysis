"""
STEP 2 - Turn each labeled trade into one row of model inputs ("features").

Run STEP 1 first:   python src/02_make_features.py

Reads : out/phase1_{trades,pairs,eg_all}.csv                 (from step 1)
        inputs/sp500.csv, inputs/sp500_px_dev_to_2025.csv
        inputs/market_context_dev_to_2025.csv                (VIX + 11 sector ETFs, frozen download)
Writes: out/model_ready_causal.csv            <- the file to train on
        out/model_ready_sameclose_idealized.csv  <- reference only (VIX/ETF at entry-day close)
        out/model_ready_columns.json          <- which column is a feature / id / audit / target

TIMING RULES (what keeps inputs honest):
  * "Formation" columns (half-life, EG p-value, hedge, spread_sd_pct, formation_corr) come from the
    PRIOR calendar year only.
  * Pair-leg columns (entry_z, velocity, RSI, z-vol) use prices up to and including the ENTRY-day close.
    That is the same close that triggers the trade in step 1 (same-close trigger/fill) - an idealized
    execution assumption, NOT proven live-tradable.
  * Market context (VIX, sector ETF momentum) in the *_causal file is taken from the last market day
    STRICTLY BEFORE the entry day (VIX is published after the stock close). Asserted for every row.
  * Outcome columns (exit_z, days_held, gains, costs, outcome) are AUDIT ONLY - never model inputs.
"""
import json
import os
import numpy as np
import pandas as pd

COST_RATE = 0.001                      # must equal step 1
RSI_N, ZVOL_N, MOM_N = 14, 20, 20      # RSI window, z-vol window, sector-ETF momentum window (days)

# GICS sector (from sp500.csv) -> the SPDR sector ETF used for "sector momentum"
SECTOR_ETF = {
    'Energy': 'XLE', 'Materials': 'XLB', 'Industrials': 'XLI',
    'Consumer Discretionary': 'XLY', 'Consumer Staples': 'XLP',
    'Health Care': 'XLV', 'Financials': 'XLF',
    'Information Technology': 'XLK', 'Communication Services': 'XLC',
    'Utilities': 'XLU', 'Real Estate': 'XLRE',
}

# Column roles. Core = the 7 groups on the "Model Inputs" slide.
CORE_FEATURES = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'vix_prev1d',
                 'sector_etf_mom_20d_prev1d', 'halflife_d', 'eg_p_maxlag1', 'z_vol_20d', 'spread_sd_pct']
EXTRA_FEATURES = ['eg_p_aic', 'hedge', 'formation_corr']
IDENTIFIERS = ['cycle', 'pair', 'y', 'x', 'gics_sector', 'sub_industry', 'entry', 'exit']
AUDIT_NEVER_TRAIN = ['exit_z', 'days_held', 'gross_gain_usd', 'cost_usd', 'net_pnl_usd', 'outcome', 'deadline_d', 'split']
TARGET = ['label']

# ------------------------------------------------------------------ load + safety
px = pd.read_csv('inputs/sp500_px_dev_to_2025.csv', index_col=0, parse_dates=True)
assert px.index.max() <= pd.Timestamp('2025-12-31')
sp500 = pd.read_csv('inputs/sp500.csv')
sector_of = dict(zip(sp500['Symbol'], sp500['GICS Sector']))
mkt = pd.read_csv('inputs/market_context_dev_to_2025.csv', index_col=0, parse_dates=True)
assert mkt.index.max() <= pd.Timestamp('2025-12-31')
vix = mkt['^VIX'].ffill()
# 20-day momentum of each sector ETF = close / close 20 days earlier - 1
etf_mom = {etf: mkt[etf] / mkt[etf].shift(MOM_N) - 1.0 for etf in SECTOR_ETF.values()}

# Dollar-P/L totals from the half-life run, used as an independent cross-check.
PUBLISHED_NET = {'train': -1492.56, 'validation': 10.05}


def prev_market_day(entry):
    """Last market date strictly before the entry date."""
    pos = mkt.index.searchsorted(entry)    # first index >= entry
    return mkt.index[pos - 1]


def rsi_wilder(s, n=RSI_N):
    """Standard Wilder RSI (0-100) computed on the SPREAD series."""
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build():
    trades = pd.read_csv('out/phase1_trades.csv', parse_dates=['entry', 'exit'])
    pairs = pd.read_csv('out/phase1_pairs.csv')
    eg = pd.read_csv('out/phase1_eg_all.csv')
    eg['unordered'] = eg.apply(lambda r: '/'.join(sorted([r['a'], r['b']])), axis=1)
    corr_map = {(r['cycle'], r['unordered']): r['corr'] for _, r in eg.iterrows()}

    # ---- per pair: rebuild the spread/z-score series exactly as in step 1
    series, calib = {}, {}
    for _, p in pairs.iterrows():
        key = (p['cycle'], p['pair'])
        trade_year = int(key[0][1:])                                    # 'T2019' -> 2019
        pc = px.loc[:f'{trade_year}-12-31', [p['y'], p['x']]].ffill().dropna()   # history up to year end
        f = px.loc[f'{trade_year-1}-01-01':f'{trade_year-1}-12-31', [p['y'], p['x']]].ffill().dropna()  # formation year
        h = float(np.polyfit(f[p['x']], f[p['y']], 1)[0])               # refit hedge (CSV only stores 4 decimals)
        assert abs(h - p['hedge']) < 0.001, f'hedge refit drift for {key}'
        mu = (f[p['y']] - h * f[p['x']]).mean()
        sd = (f[p['y']] - h * f[p['x']]).std()
        spr = pc[p['y']] - h * pc[p['x']]
        z = (spr - mu) / sd
        series[key] = pd.DataFrame({'z': z, 'rsi': rsi_wilder(spr), 'zvol': z.rolling(ZVOL_N).std()}, index=pc.index)
        calib[key] = (h, sd, pc)

    # ---- per trade: compute the feature row
    rows, mism_z, mism_lab = [], 0, 0
    for _, t in trades.iterrows():
        key = (t['cycle'], t['pair'])
        p = pairs[(pairs['cycle'] == t['cycle']) & (pairs['pair'] == t['pair'])].iloc[0]
        s = series[key]
        h, sd, pc = calib[key]
        i = s.index.get_loc(t['entry'])          # row number of the entry day
        j = s.index.get_loc(t['exit'])           # row number of the exit day
        ze, zx = float(s['z'].iloc[i]), float(s['z'].iloc[j])
        if abs(ze - t['z']) > 0.011:             # step 1 stored z rounded to 2 decimals
            mism_z += 1
        side = int(np.sign(ze))
        # re-derive money + label independently as a check on step 1
        cap_in = float(pc[p['y']].iloc[i] + h * pc[p['x']].iloc[i])
        cap_out = float(pc[p['y']].iloc[j] + h * pc[p['x']].iloc[j])
        gain = side * (ze - zx) * sd
        cost = COST_RATE * (cap_in + cap_out)
        if int(t['outcome'] == 'revert' and gain > cost) != int(t['label']):
            mism_lab += 1

        sector = sector_of.get(p['y'])
        etf = SECTOR_ETF.get(sector)
        pm = prev_market_day(t['entry'])
        assert pm < t['entry'], f'market context not strictly prior for {key} {t["entry"]}'
        mom_prev = etf_mom[etf].asof(pm) if etf else np.nan                 # causal version
        mom_same = etf_mom[etf].asof(t['entry']) if etf else np.nan         # idealized version

        rows.append({
            # identifiers / metadata
            'cycle': t['cycle'], 'pair': t['pair'], 'y': p['y'], 'x': p['x'],
            'gics_sector': sector, 'sub_industry': p['sub_industry'],
            'entry': t['entry'].date(), 'exit': t['exit'].date(),
            # entry-time features (data up to the entry close)
            'entry_z': round(ze, 4),
            'abs_z': round(abs(ze), 4),
            'side': side,
            'z_vel_1d': round(ze - float(s['z'].iloc[i - 1]), 4) if i >= 1 else np.nan,   # change in z over 1 day
            'z_vel_5d': round(ze - float(s['z'].iloc[i - 5]), 4) if i >= 5 else np.nan,   # change in z over 5 days
            'spread_rsi_14': round(float(s['rsi'].iloc[i]), 2),
            'z_vol_20d': round(float(s['zvol'].iloc[i]), 4),                              # 20-day std of z
            'vix_prev1d': round(float(vix.asof(pm)), 2),
            'sector_etf_mom_20d_prev1d': round(float(mom_prev), 4) if pd.notna(mom_prev) else np.nan,
            'vix': round(float(vix.asof(t['entry'])), 2),
            'sector_etf_mom_20d': round(float(mom_same), 4) if pd.notna(mom_same) else np.nan,
            # formation-year features (frozen before the trading year)
            'halflife_d': p['halflife_d'],
            'eg_p_maxlag1': p['p_maxlag1'],
            'eg_p_aic': p['p_aic'],
            'hedge': p['hedge'],
            'formation_corr': corr_map.get((t['cycle'], '/'.join(sorted([p['y'], p['x']])))),
            'spread_sd_pct': p['spread_sd_pct'],
            # audit / outcome fields (known only AFTER entry): NEVER features
            'exit_z': t['exit_z'],
            'days_held': int(j - i),
            'gross_gain_usd': round(gain, 4),
            'cost_usd': round(cost, 4),
            'net_pnl_usd': round(gain - cost, 4),
            'outcome': t['outcome'],
            'deadline_d': p['deadline_d'],
            'split': 'train' if t['cycle'] <= 'T2024' else 'validation',    # T2017-T2024 train, T2025 validation
            # target
            'label': int(t['label']),
        })

    df = pd.DataFrame(rows)
    SAMECLOSE_ONLY = ['vix', 'sector_etf_mom_20d']
    CAUSAL_ONLY = ['vix_prev1d', 'sector_etf_mom_20d_prev1d']
    df.drop(columns=SAMECLOSE_ONLY).to_csv('out/model_ready_causal.csv', index=False)
    df.drop(columns=CAUSAL_ONLY).to_csv('out/model_ready_sameclose_idealized.csv', index=False)

    print(f'rows {len(df)} | entry-z mismatches: {mism_z} | label recompute mismatches: {mism_lab}')
    print(df.groupby('split')['label'].agg(['count', 'sum', 'mean']).round(4).to_string())
    for split, g in df.groupby('split'):
        got = round(float(g['net_pnl_usd'].sum()), 2)
        want = PUBLISHED_NET[split]
        print(f'  net_pnl sum {split}: {got} -> ' + ('MATCH' if abs(got - want) < 0.5 else f'MISMATCH (published {want})'))
    return df


os.makedirs('out', exist_ok=True)
build()

roles = {
    'core_features_slide': CORE_FEATURES,
    'extra_candidate_features': EXTRA_FEATURES,
    'identifiers_metadata': IDENTIFIERS,
    'audit_outcome_never_train': AUDIT_NEVER_TRAIN,
    'target': TARGET,
}
with open('out/model_ready_columns.json', 'w') as fh:
    json.dump(roles, fh, indent=2)
print('wrote out/model_ready_columns.json')
