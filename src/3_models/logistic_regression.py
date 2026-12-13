"""
Logistic-regression model for predicting profitable pairs trades.

Each "run" is one model configuration (penalty, C). A run trains on 2017-2024, validates
on 2025, and writes the SAME baseline comparison set into its own subfolder:
    out/model_analysis/logistic_regression/<run_name>/
      <run_name>_pr_curve.png         precision-recall curve vs no-skill baseline
      <run_name>_economic_curve.png   cumulative P/L + cumulative hit rate (top-k by confidence)
      <run_name>_metrics.csv          one-row headline metrics for cross-model comparison

Runs defined at the bottom:
    baseline  : L2 penalty, C=1.0        (the frozen reference model)
    l1_penalty: L1 penalty, C=1.0        (sparse - can zero out redundant features)
    c_tuning  : sweeps C on L2, keeps the best by validation PR-AUC

Run from the project root:  python src/logistic_regression.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             confusion_matrix, precision_score, recall_score, f1_score, accuracy_score,
                             precision_recall_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT_OUT = 'out/model_analysis/logistic_regression'

# ------------------------------------------------------------------ load & split (shared by all runs)
data = pd.read_csv('out/model_ready_causal.csv')

# 15 inputs the model may use (12 core + 3 extra). Everything else is id / outcome / target.
FEATURES = ['entry_z', 'abs_z', 'side', 'z_vel_1d', 'z_vel_5d', 'spread_rsi_14', 'z_vol_20d',
            'vix_prev1d', 'sector_etf_mom_20d_prev1d', 'halflife_d', 'eg_p_maxlag1', 'eg_p_aic',
            'hedge', 'formation_corr', 'spread_sd_pct']
TARGET = 'label'

train = data[data.split == 'train']
val = data[data.split == 'validation']
X_train, y_train = train[FEATURES], train[TARGET]
X_val, y_val = val[FEATURES], val[TARGET]
base_rate = y_val.mean()

print('class balance (fraction of winners):')
print(f'  train      {y_train.mean():.4f}  ({y_train.sum()} winners of {len(y_train)})')
print(f'  validation {y_val.mean():.4f}  ({y_val.sum()} winners of {len(y_val)})')


def make_pipe(penalty='l2', C=1.0):
    """Build the impute -> scale -> logistic-regression pipeline for a given penalty/C.
    sklearn 1.9 expresses the penalty via l1_ratio: 0 = pure L2, 1 = pure L1.
    L1/elasticnet need the 'saga' solver; pure L2 uses the default 'lbfgs'."""
    l1_ratio = 1.0 if penalty == 'l1' else 0.0
    solver = 'saga' if penalty == 'l1' else 'lbfgs'
    return Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('model', LogisticRegression(l1_ratio=l1_ratio, C=C, solver=solver,
                                     class_weight='balanced', max_iter=5000, random_state=42)),
    ])


def evaluate_and_save(pipe, run_name, note='', features=FEATURES):
    """Fit is assumed done. Compute metrics on 2025, write PR curve + economic curve + metrics row
    into out/model_analysis/logistic_regression/<run_name>/. Returns the metrics dict.
    `features` lets a run use a subset of columns (e.g. the z-removal experiment)."""
    out_dir = f'{ROOT_OUT}/{run_name}'
    os.makedirs(out_dir, exist_ok=True)

    p_val = pipe.predict_proba(val[features])[:, 1]

    print('\n' + '=' * 60)
    print(f'RUN: {run_name}   {note}')
    print('=' * 60)

    # coefficients (shows L1 zeroing-out, if any)
    coefs = pd.Series(pipe.named_steps['model'].coef_[0], index=features).sort_values(key=abs, ascending=False)
    n_zero = int((coefs == 0).sum())
    print(f'coefficients (sorted by influence; {n_zero} zeroed):')
    print(coefs.round(4).to_string())

    roc = roc_auc_score(y_val, p_val)
    pr = average_precision_score(y_val, p_val)
    ll = log_loss(y_val, p_val)
    print(f'\nROC-AUC {roc:.4f} | PR-AUC {pr:.4f} (base {base_rate:.4f}) | log-loss {ll:.4f}')

    pred_05 = (p_val >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred_05).ravel()
    print(f'@0.5  TP={tp} FP={fp} FN={fn} TN={tn}  '
          f'prec {precision_score(y_val, pred_05, zero_division=0):.4f} '
          f'rec {recall_score(y_val, pred_05, zero_division=0):.4f} '
          f'F1 {f1_score(y_val, pred_05, zero_division=0):.4f}')

    # ---- economic test: rank by confidence, take top-k% ----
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
        top = econ.iloc[:n]
        print(f'  {k*100:4.0f}%  |  {n:4d}  |  {top.label.mean():.3f}   |  {top.net_pnl_usd.sum():8.2f}   |  {top.net_pnl_usd.mean():7.3f}')

    # ---- economic curve figure ----
    econ['cum_pnl'] = econ['net_pnl_usd'].cumsum()
    econ['frac_taken'] = (np.arange(len(econ)) + 1) / len(econ)
    econ['cum_hit'] = econ['label'].expanding().mean()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{run_name} - economic value of ranking by confidence (2025 validation)', fontsize=13)
    ax[0].plot(econ['frac_taken'] * 100, econ['cum_pnl'], color='#2a9d8f')
    ax[0].axhline(0, color='black', lw=0.8)
    ax[0].set_xlabel('% of trades taken (most confident first)')
    ax[0].set_ylabel('cumulative net P/L ($)')
    ax[0].set_title('Cumulative P/L')
    ax[1].plot(econ['frac_taken'] * 100, econ['cum_hit'], color='#264653', label='model-ranked hit rate')
    ax[1].axhline(base_rate, color='red', ls='--', lw=1, label=f'base rate {base_rate:.3f}')
    ax[1].set_xlabel('% of trades taken (most confident first)')
    ax[1].set_ylabel('cumulative hit rate')
    ax[1].set_title('Hit rate vs baseline')
    ax[1].legend(fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f'{out_dir}/{run_name}_economic_curve.png', dpi=120)
    plt.close(fig)

    # ---- PR curve figure ----
    prec, rec, _ = precision_recall_curve(y_val, p_val)
    fig2, axp = plt.subplots(figsize=(7, 6))
    axp.plot(rec, prec, color='#2a9d8f', lw=2, label=f'{run_name} (PR-AUC = {pr:.3f})')
    axp.axhline(base_rate, color='red', ls='--', lw=1.2, label=f'no-skill baseline {base_rate:.3f}')
    axp.set_xlabel('recall (of real winners, fraction caught)')
    axp.set_ylabel('precision (of trades taken, fraction that won)')
    axp.set_title(f'Precision-Recall curve - {run_name} (2025)')
    axp.set_xlim(0, 1)
    axp.set_ylim(0, max(0.5, float(prec.max()) * 1.05))
    axp.grid(True, alpha=0.3)
    axp.legend()
    plt.tight_layout()
    plt.savefig(f'{out_dir}/{run_name}_pr_curve.png', dpi=120)
    plt.close(fig2)

    # ---- metrics row ----
    row = {'model': run_name, 'val_trades': len(y_val), 'base_rate': round(base_rate, 4),
           'roc_auc': round(roc, 4), 'pr_auc': round(pr, 4), 'log_loss': round(ll, 4),
           'pnl_top20_total': round(pnl_top20, 2), 'hit_top20': round(hit_top20, 4),
           'pnl_take_all_total': round(take_all_total, 2), 'n_coef_zero': n_zero}
    pd.DataFrame([row]).to_csv(f'{out_dir}/{run_name}_metrics.csv', index=False)
    print(f'saved -> {out_dir}/  (pr_curve, economic_curve, metrics.csv)')
    return row


# ================================================================== RUNS
all_rows = []

# 1) BASELINE - L2, C=1.0 (reproduces the frozen reference)
pipe_base = make_pipe(penalty='l2', C=1.0)
pipe_base.fit(X_train, y_train)
all_rows.append(evaluate_and_save(pipe_base, 'baseline', 'L2 penalty, C=1.0'))

# 2) FEATURE DE-DUP - entry_z and abs_z are near-duplicates. Try dropping each to see if
#    removing the double-counting of z-magnitude helps. (abs_z + side together recover entry_z.)
FEATS_NO_ENTRY = [f for f in FEATURES if f != 'entry_z']
FEATS_NO_ABS = [f for f in FEATURES if f != 'abs_z']

pipe_ne = make_pipe(penalty='l2', C=1.0)
pipe_ne.fit(X_train[FEATS_NO_ENTRY], y_train)
all_rows.append(evaluate_and_save(pipe_ne, 'dedup_drop_entry_z', 'drop entry_z (keep abs_z+side)',
                                  features=FEATS_NO_ENTRY))

pipe_na = make_pipe(penalty='l2', C=1.0)
pipe_na.fit(X_train[FEATS_NO_ABS], y_train)
all_rows.append(evaluate_and_save(pipe_na, 'dedup_drop_abs_z', 'drop abs_z (keep entry_z)',
                                  features=FEATS_NO_ABS))

# 3) DOLLAR-WEIGHTED - weight each training trade by |net P/L| so the model cares more about
#    getting the BIG-MONEY trades right (directly targets "confident trades make no money").
#    Weights come from the training labels only (no validation leakage).
w_train = train['net_pnl_usd'].abs().clip(upper=train['net_pnl_usd'].abs().quantile(0.99))
w_train = (w_train / w_train.mean()).values     # normalise so average weight ~ 1
pipe_dw = make_pipe(penalty='l2', C=1.0)
pipe_dw.fit(X_train, y_train, model__sample_weight=w_train)
all_rows.append(evaluate_and_save(pipe_dw, 'dollar_weighted', 'train rows weighted by |net P/L|'))

# 3b) COMBINED - drop entry_z AND dollar-weight (best de-dup + best economic objective together)
pipe_combo = make_pipe(penalty='l2', C=1.0)
pipe_combo.fit(X_train[FEATS_NO_ENTRY], y_train, model__sample_weight=w_train)
all_rows.append(evaluate_and_save(pipe_combo, 'combo_dropentry_dollar',
                                  'drop entry_z + dollar-weighted', features=FEATS_NO_ENTRY))

# 3c) BEST-OF-ALL-WORLDS - drop entry_z + dollar-weight + C re-tuned ON THIS SETUP.
#     Important: we re-sweep C here rather than reuse the baseline's best C (0.3), because the
#     optimal C can shift once the feature set and sample weights change.
print('\n--- re-tuning C for the combo setup (drop entry_z + dollar-weighted) ---')
combo_tune = []
for C in [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]:
    pc = make_pipe(penalty='l2', C=C)
    pc.fit(X_train[FEATS_NO_ENTRY], y_train, model__sample_weight=w_train)
    combo_tune.append({'C': C, 'pr_auc': average_precision_score(y_val, pc.predict_proba(val[FEATS_NO_ENTRY])[:, 1])})
combo_tune_df = pd.DataFrame(combo_tune)
print(combo_tune_df.round(4).to_string(index=False))
best_C_combo = float(combo_tune_df.loc[combo_tune_df.pr_auc.idxmax(), 'C'])
print(f'best C for combo setup: {best_C_combo}')

pipe_best_combo = make_pipe(penalty='l2', C=best_C_combo)
pipe_best_combo.fit(X_train[FEATS_NO_ENTRY], y_train, model__sample_weight=w_train)
all_rows.append(evaluate_and_save(pipe_best_combo, 'combo_best',
                                  f'drop entry_z + dollar-weighted + best C={best_C_combo}',
                                  features=FEATS_NO_ENTRY))

# 4) C TUNING - sweep C on L2, pick the best by validation PR-AUC
print('\n' + '#' * 60)
print('C TUNING (L2): scanning C on validation PR-AUC')
print('#' * 60)
C_GRID = [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
tune_rows = []
for C in C_GRID:
    pipe_c = make_pipe(penalty='l2', C=C)
    pipe_c.fit(X_train, y_train)
    p = pipe_c.predict_proba(X_val)[:, 1]
    tune_rows.append({'C': C, 'pr_auc': average_precision_score(y_val, p),
                      'roc_auc': roc_auc_score(y_val, p), 'log_loss': log_loss(y_val, p)})
tune_df = pd.DataFrame(tune_rows)
print(tune_df.round(4).to_string(index=False))
best_C = float(tune_df.loc[tune_df.pr_auc.idxmax(), 'C'])
print(f'best C by PR-AUC: {best_C}')

# save the C-sweep table + a small plot in the c_tuning folder
c_dir = f'{ROOT_OUT}/c_tuning'
os.makedirs(c_dir, exist_ok=True)
tune_df.to_csv(f'{c_dir}/c_sweep.csv', index=False)
figc, axc = plt.subplots(figsize=(8, 5))
axc.semilogx(tune_df.C, tune_df.pr_auc, '-o', label='PR-AUC')
axc.axhline(base_rate, color='red', ls='--', lw=1, label=f'no-skill {base_rate:.3f}')
axc.axvline(best_C, color='green', ls=':', lw=1, label=f'best C = {best_C}')
axc.set_xlabel('C (inverse regularization strength; smaller = simpler)')
axc.set_ylabel('validation PR-AUC')
axc.set_title('C tuning (L2): validation PR-AUC vs C')
axc.grid(True, alpha=0.3)
axc.legend()
plt.tight_layout()
plt.savefig(f'{c_dir}/c_sweep.png', dpi=120)
plt.close(figc)

# train the best-C model and save its full artifact set
pipe_best = make_pipe(penalty='l2', C=best_C)
pipe_best.fit(X_train, y_train)
all_rows.append(evaluate_and_save(pipe_best, 'c_tuning', f'L2 penalty, best C={best_C}'))

# ================================================================== comparison table
summary = pd.DataFrame(all_rows)
summary.to_csv(f'{ROOT_OUT}/comparison.csv', index=False)
print('\n' + '=' * 60)
print('RUN COMPARISON (2025 validation)')
print('=' * 60)
print(summary[['model', 'roc_auc', 'pr_auc', 'log_loss', 'pnl_top20_total', 'hit_top20', 'n_coef_zero']].to_string(index=False))
print(f'\nsaved comparison -> {ROOT_OUT}/comparison.csv')
