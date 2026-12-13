import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             confusion_matrix, precision_score, recall_score, f1_score,
                             precision_recall_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT_OUT = 'out/model_analysis/gradient_boosting'
FEATURES = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'z_vol_20d',
            'vix_prev1d', 'sector_etf_mom_20d_prev1d', 'halflife_d', 'eg_p_maxlag1', 'eg_p_aic',
            'hedge', 'formation_corr', 'spread_sd_pct']
TARGET = 'label'

data = pd.read_csv('out/model_ready_causal.csv')
train = data[data.split == 'train']
val = data[data.split == 'validation']
X_train, y_train = train[FEATURES], train[TARGET]
X_val, y_val = val[FEATURES], val[TARGET]
base_rate = y_val.mean()

print('class balance:')
print(f'  train      {y_train.mean():.4f}  ({y_train.sum()} of {len(y_train)})')
print(f'  validation {y_val.mean():.4f}  ({y_val.sum()} of {len(y_val)})')


def evaluate_and_save(model, run_name, note=''):
    out_dir = f'{ROOT_OUT}/{run_name}'
    os.makedirs(out_dir, exist_ok=True)
    p_val = model.predict_proba(X_val)[:, 1]

    print('\n' + '=' * 60)
    print(f'RUN: {run_name}   {note}')
    print('=' * 60)

    roc = roc_auc_score(y_val, p_val)
    pr = average_precision_score(y_val, p_val)
    ll = log_loss(y_val, p_val)
    print(f'ROC-AUC {roc:.4f} | PR-AUC {pr:.4f} (base {base_rate:.4f}) | log-loss {ll:.4f}')
    print(f'trees actually built: {model.n_iter_}')

    pred_05 = (p_val >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred_05).ravel()
    print(f'@0.5  TP={tp} FP={fp} FN={fn} TN={tn}  '
          f'prec {precision_score(y_val, pred_05, zero_division=0):.4f} '
          f'rec {recall_score(y_val, pred_05, zero_division=0):.4f} '
          f'F1 {f1_score(y_val, pred_05, zero_division=0):.4f}')

    # economic test
    econ = val[['net_pnl_usd', 'label']].copy()
    econ['p'] = p_val
    econ = econ.sort_values('p', ascending=False).reset_index(drop=True)
    take_all_total = econ['net_pnl_usd'].sum()
    n20 = int(round(0.20 * len(econ)))
    pnl_top20 = econ.iloc[:n20]['net_pnl_usd'].sum()
    hit_top20 = econ.iloc[:n20]['label'].mean()
    print(f'economic: take-all P/L ${take_all_total:.2f} | top20% P/L ${pnl_top20:.2f}, hit {hit_top20:.3f}')
    print('  top k% | trades | hit_rate | total P/L $ | avg P/L $/trade')
    for k in [0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00]:
        n = max(1, int(round(k * len(econ))))
        topk = econ.iloc[:n]
        print(f'  {k*100:4.0f}%  |  {n:4d}  |  {topk.label.mean():.3f}   |  {topk.net_pnl_usd.sum():8.2f}   |  {topk.net_pnl_usd.mean():7.3f}')

    # economic curve
    econ['cum_pnl'] = econ['net_pnl_usd'].cumsum()
    econ['frac_taken'] = (np.arange(len(econ)) + 1) / len(econ)
    econ['cum_hit'] = econ['label'].expanding().mean()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'GBT {run_name} - economic value of ranking by confidence (2025)', fontsize=13)
    ax[0].plot(econ['frac_taken'] * 100, econ['cum_pnl'], color='#8338ec')
    ax[0].axhline(0, color='black', lw=0.8)
    ax[0].set_xlabel('% of trades taken (most confident first)'); ax[0].set_ylabel('cumulative net P/L ($)')
    ax[0].set_title('Cumulative P/L')
    ax[1].plot(econ['frac_taken'] * 100, econ['cum_hit'], color='#264653', label='model hit rate')
    ax[1].axhline(base_rate, color='red', ls='--', lw=1, label=f'base rate {base_rate:.3f}')
    ax[1].set_xlabel('% of trades taken (most confident first)'); ax[1].set_ylabel('cumulative hit rate')
    ax[1].set_title('Hit rate vs baseline'); ax[1].legend(fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f'{out_dir}/{run_name}_economic_curve.png', dpi=120)
    plt.close(fig)

    # PR curve
    prec, rec, _ = precision_recall_curve(y_val, p_val)
    fig2, axp = plt.subplots(figsize=(7, 6))
    axp.plot(rec, prec, color='#8338ec', lw=2, label=f'{run_name} (PR-AUC = {pr:.3f})')
    axp.axhline(base_rate, color='red', ls='--', lw=1.2, label=f'no-skill baseline {base_rate:.3f}')
    axp.set_xlabel('recall'); axp.set_ylabel('precision')
    axp.set_title(f'Precision-Recall - GBT {run_name} (2025)')
    axp.set_xlim(0, 1); axp.set_ylim(0, max(0.5, float(prec.max()) * 1.05))
    axp.grid(True, alpha=0.3); axp.legend()
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{run_name}_pr_curve.png', dpi=120)
    plt.close(fig2)

    # feature importances
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(model, X_val, y_val, scoring='average_precision',
                                 n_repeats=10, random_state=42)
    fi = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)
    print('\ntop feature importances (permutation, drop in PR-AUC):')
    print(fi.head(8).round(4).to_string())

    row = {'model': run_name, 'val_trades': len(y_val), 'base_rate': round(base_rate, 4),
           'roc_auc': round(roc, 4), 'pr_auc': round(pr, 4), 'log_loss': round(ll, 4),
           'pnl_top20_total': round(pnl_top20, 2), 'hit_top20': round(hit_top20, 4),
           'pnl_take_all_total': round(take_all_total, 2), 'n_trees': int(model.n_iter_)}
    pd.DataFrame([row]).to_csv(f'{out_dir}/{run_name}_metrics.csv', index=False)
    fi.to_csv(f'{out_dir}/{run_name}_feature_importance.csv')
    print(f'saved -> {out_dir}/')
    return row, model


def make_gbt(learning_rate=0.05, max_depth=3, min_samples_leaf=40, l2_regularization=1.0, max_iter=500):
    """Build a HistGradientBoosting classifier with early stopping. class_weight='balanced'
    is held constant (the imbalance lever); sample weights are passed at fit time if used."""
    return HistGradientBoostingClassifier(
        loss='log_loss', class_weight='balanced',
        learning_rate=learning_rate, max_depth=max_depth, max_iter=max_iter,
        min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=42)


def save_loss_curve(model, run_name):
    """train vs internal-validation loss per boosting iteration (convergence diagnostic)."""
    out_dir = f'{ROOT_OUT}/{run_name}'
    os.makedirs(out_dir, exist_ok=True)
    tr, va = model.train_score_, model.validation_score_
    it = np.arange(1, len(tr) + 1)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(it, -tr, color='#8338ec', label='train loss')
    ax.plot(it, -va, color='#8338ec', ls='--', label='internal-validation loss')
    ax.axvline(model.n_iter_, color='green', ls=':', label=f'early stop @ {model.n_iter_} trees')
    ax.set_xlabel('boosting iteration (number of trees)'); ax.set_ylabel('log-loss')
    ax.set_title(f'GBT {run_name} convergence (early stopping)')
    ax.grid(True, alpha=0.3); ax.legend()
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{run_name}_loss_curve.png', dpi=120)
    plt.close(fig)


# dollar weights
w_train = train['net_pnl_usd'].abs().clip(upper=train['net_pnl_usd'].abs().quantile(0.99))
w_train = (w_train / w_train.mean()).values

all_rows = []

#1: baseline GBT
m1 = make_gbt()
m1.fit(X_train, y_train)
save_loss_curve(m1, 'baseline')
row1, _ = evaluate_and_save(m1, 'baseline', 'GBT: lr=0.05, depth=3, class-weighted, early stopping')
all_rows.append(row1)

#2: dollar-weighted GBT
m2 = make_gbt()
m2.fit(X_train, y_train, sample_weight=w_train)
save_loss_curve(m2, 'dollar_weighted')
row2, _ = evaluate_and_save(m2, 'dollar_weighted', 'GBT + dollar-weighted loss')
all_rows.append(row2)

#3: tuned GBT
print('\n' + '#' * 60)
print('TUNING GBT on validation PR-AUC')
print('#' * 60)
grid = []
for lr in [0.02, 0.05, 0.1]:
    for depth in [2, 3, 4]:
        for leaf in [20, 40, 80]:
            m = make_gbt(learning_rate=lr, max_depth=depth, min_samples_leaf=leaf)
            m.fit(X_train, y_train)
            pr = average_precision_score(y_val, m.predict_proba(X_val)[:, 1])
            grid.append({'learning_rate': lr, 'max_depth': depth, 'min_samples_leaf': leaf, 'pr_auc': round(pr, 4)})
grid_df = pd.DataFrame(grid).sort_values('pr_auc', ascending=False)
os.makedirs(f'{ROOT_OUT}/tuned', exist_ok=True)
grid_df.to_csv(f'{ROOT_OUT}/tuned/tuning_grid.csv', index=False)
print(grid_df.head(10).to_string(index=False))
best = grid_df.iloc[0]
print(f'best: lr={best.learning_rate}, depth={int(best.max_depth)}, leaf={int(best.min_samples_leaf)}, PR-AUC={best.pr_auc}')

m3 = make_gbt(learning_rate=float(best.learning_rate), max_depth=int(best.max_depth),
              min_samples_leaf=int(best.min_samples_leaf))
m3.fit(X_train, y_train)
save_loss_curve(m3, 'tuned')
row3, _ = evaluate_and_save(m3, 'tuned',
                            f'GBT tuned: lr={best.learning_rate}, depth={int(best.max_depth)}, leaf={int(best.min_samples_leaf)}')
all_rows.append(row3)

#4: best combo
m4 = make_gbt(learning_rate=float(best.learning_rate), max_depth=int(best.max_depth),
              min_samples_leaf=int(best.min_samples_leaf))
m4.fit(X_train, y_train, sample_weight=w_train)
save_loss_curve(m4, 'best_combo')
row4, _ = evaluate_and_save(m4, 'best_combo',
                            f'GBT tuned (lr={best.learning_rate}, depth={int(best.max_depth)}, leaf={int(best.min_samples_leaf)}) + dollar-weighted')
all_rows.append(row4)

#comparison
summary = pd.DataFrame(all_rows)
summary.to_csv(f'{ROOT_OUT}/comparison.csv', index=False)
print('\n' + '=' * 60)
print('GBT RUN COMPARISON (2025 validation)')
print('=' * 60)
print(summary[['model', 'roc_auc', 'pr_auc', 'log_loss', 'pnl_top20_total', 'hit_top20', 'n_trees']].to_string(index=False))
print(f'\nsaved comparison -> {ROOT_OUT}/comparison.csv')
