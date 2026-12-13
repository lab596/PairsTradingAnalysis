"""Walk ONE trade from raw prices to its label, printing every number, so you can see the pipeline by hand.
Usage: python src/03_explain_one_trade.py [row]   (default row 0; needs out/ from steps 1-2)"""
import sys
import numpy as np, pandas as pd
row = int(sys.argv[1]) if len(sys.argv) > 1 else 0
px = pd.read_csv('inputs/sp500_px_dev_to_2025.csv', index_col=0, parse_dates=True)
t = pd.read_csv('out/phase1_trades.csv').iloc[row]
p = pd.read_csv('out/phase1_pairs.csv').query('cycle==@t.cycle and pair==@t.pair').iloc[0]
yr = int(t.cycle[1:]); y, x = p.y, p.x
print(f'Trade: {t.pair} in trading year {yr}; entry {t.entry}, exit {t.exit}, outcome {t.outcome}, label {t.label}')
f = px.loc[f'{yr-1}-01-01':f'{yr-1}-12-31', [y, x]].ffill().dropna()
h = np.polyfit(f[x], f[y], 1)[0]
spread_f = f[y] - h*f[x]; mu, sd = spread_f.mean(), spread_f.std()
print(f'1) Formation year {yr-1}: hedge h={h:.4f} (OLS slope of {y} on {x}); spread = {y} - h*{x}')
print(f'   spread mean mu={mu:.4f}, sd={sd:.4f}; half-life {p.halflife_d} days; deadline {p.deadline_d} trading days')
pc = px.loc[f'{yr}-01-01':f'{yr}-12-31', [y, x]].ffill().dropna()
z = ((pc[y] - h*pc[x]) - mu)/sd
e, ex = pd.Timestamp(t.entry), pd.Timestamp(t.exit)
print(f'2) Trading year z-score = (spread - mu)/sd. Entry-day z = {z[e]:.4f}  (rule: enter when 2 <= |z| < 3)')
w = z.loc[e:ex]
print('3) z on each day from entry to exit (side = %+d; revert when side*z <= 0.5, stop when >= 3):' % np.sign(z[e]))
print(w.round(3).to_string())
side = np.sign(z[e])
gain = side*(z[e]-z[ex])*sd
cost = 0.001*((pc[y][e]+h*pc[x][e]) + (pc[y][ex]+h*pc[x][ex]))
print(f'4) gain = side*(z_entry - z_exit)*sd = {gain:.4f} USD ; cost = 0.1% of gross cash in+out = {cost:.4f} USD')
print(f'   label = 1 only if outcome == revert AND gain > cost -> {int(t.outcome=="revert" and gain>cost)} (file says {t.label})')
