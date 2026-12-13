"""
DATA AUDIT - answer "can I trust the inputs?" with numbers, not faith.

Run from the project root:
    python readable/audit_data.py

It does three things:
  1. Verifies every input file against inputs/sha256.txt (detects any silent change).
  2. Reports missing-data per year for the price file: how many tickers, how many
     gaps, and how many tickers the >=99% eligibility rule would drop.
  3. Reports gaps in the market-context file (VIX + sector ETFs).

Nothing here changes any data; it only measures it.
"""
import hashlib
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, 'inputs')


def check_hashes():
    print('=' * 70)
    print('1. INPUT INTEGRITY  (inputs/sha256.txt)')
    print('=' * 70)
    sha_path = os.path.join(INP, 'sha256.txt')
    if not os.path.exists(sha_path):
        print('  no sha256.txt found - cannot verify integrity')
        return
    for line in open(sha_path):
        line = line.strip()
        if not line:
            continue
        # support both "<hash>  <file>" and "<file>  <hash>" layouts
        parts = line.replace('*', ' ').split()
        if len(parts) < 2:
            continue
        a, b = parts[0], parts[-1]
        digest, name = (a, b) if len(a) == 64 else (b, a)
        name = os.path.basename(name)
        fpath = os.path.join(INP, name)
        if not os.path.exists(fpath):
            print(f'  MISSING  {name}')
            continue
        got = hashlib.sha256(open(fpath, 'rb').read()).hexdigest()
        print(f'  {"OK      " if got == digest else "CHANGED "} {name}')


def audit_prices():
    print('\n' + '=' * 70)
    print('2. PRICE DATA COMPLETENESS  (sp500_px_dev_to_2025.csv)')
    print('=' * 70)
    px = pd.read_csv(os.path.join(INP, 'sp500_px_dev_to_2025.csv'), index_col=0, parse_dates=True)
    print(f'  date range : {px.index.min().date()} .. {px.index.max().date()}')
    print(f'  rows (days): {len(px)}    columns (tickers): {px.shape[1]}')
    print(f'  total cells: {px.size}    missing cells: {int(px.isna().sum().sum())} '
          f'({100 * px.isna().sum().sum() / px.size:.3f}%)')
    print('\n  per formation year (what step 1 actually screens on):')
    print('  year | tickers | >=99% rule keeps | would drop | gaps filled by ffill')
    for Y in range(2016, 2026):
        fw = px.loc[f'{Y}-01-01':f'{Y}-12-31']
        if fw.empty:
            continue
        present = fw.notna().mean()
        keep = int((present >= 0.99).sum())
        drop = int((present < 0.99).sum())
        # gaps that survive the 99% rule and get forward-filled
        kept_cols = present[present >= 0.99].index
        gaps = int(fw[kept_cols].isna().sum().sum())
        print(f'  {Y} |   {fw.shape[1]:4d}  |      {keep:4d}        |    {drop:4d}    |   {gaps:5d}')
    print('\n  note: "gaps filled by ffill" = cells carried forward from the prior day.')
    print('  that is an assumption (price unchanged on a halt), not a measurement.')


def audit_market():
    print('\n' + '=' * 70)
    print('3. MARKET-CONTEXT COMPLETENESS  (market_context_dev_to_2025.csv)')
    print('=' * 70)
    mkt = pd.read_csv(os.path.join(INP, 'market_context_dev_to_2025.csv'), index_col=0, parse_dates=True)
    print(f'  date range : {mkt.index.min().date()} .. {mkt.index.max().date()}')
    print(f'  columns    : {", ".join(mkt.columns)}')
    miss = mkt.isna().sum()
    for col, n in miss.items():
        first_valid = mkt[col].first_valid_index()
        tag = f'(first data {first_valid.date()})' if first_valid is not None else '(all missing)'
        print(f'  {col:8s} missing {int(n):4d}  {tag if n else ""}')
    print('\n  reminder: XLC (Communication Services ETF) launched mid-2018, so early')
    print('  2016-2018 sector-momentum values for that sector are legitimately absent.')


if __name__ == '__main__':
    check_hashes()
    audit_prices()
    audit_market()
    print('\ndone. these are measurements of the frozen inputs, not opinions.')
