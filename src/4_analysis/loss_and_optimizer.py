"""
Loss-function and optimizer study for the logistic-regression model.

This script isolates the two comparisons the project centers on:

  (A) LOSS FUNCTION:  unweighted BCE  vs  class-weighted BCE
      Same model, same optimizer, same features. The ONLY change is whether the loss
      weights the rare profitable class. Shows the precision/recall shift.

  (B) OPTIMIZER:      full-batch gradient descent (lbfgs)  vs  stochastic GD (SGD)
      Same logistic model and loss. The ONLY change is the optimization algorithm.
      Produces train/validation LOSS CURVES (loss vs epoch) and a learning-rate
      sensitivity / stability check for SGD.

Outputs (clean, labelled):
  out/model_analysis/logistic_regression/loss_comparison/
      loss_comparison_metrics.csv      unweighted vs class-weighted headline metrics
      loss_comparison.png              precision/recall/PR-AUC bars, both losses
  out/model_analysis/logistic_regression/optimizer/
      optimizer_loss_curves.png        train & val log-loss vs epoch: GD vs SGD
      sgd_learning_rate.png            SGD final val log-loss vs learning rate (stability)
      optimizer_metrics.csv            GD vs SGD headline metrics

Run from the project root:  python src/loss_and_optimizer.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             precision_score, recall_score, f1_score)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = 'out/model_analysis/logistic_regression'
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

# Preprocess once (fit on train only), since both studies share it. SGD in particular
# REQUIRES scaled features to converge well.
imp = SimpleImputer(strategy='median').fit(X_train)
scl = StandardScaler().fit(imp.transform(X_train))
Xtr = scl.transform(imp.transform(X_train))
Xva = scl.transform(imp.transform(X_val))


def headline(p_val):
    return {'roc_auc': round(roc_auc_score(y_val, p_val), 4),
            'pr_auc': round(average_precision_score(y_val, p_val), 4),
            'log_loss': round(log_loss(y_val, p_val), 4),
            'precision@0.5': round(precision_score(y_val, (p_val >= .5).astype(int), zero_division=0), 4),
            'recall@0.5': round(recall_score(y_val, (p_val >= .5).astype(int), zero_division=0), 4),
            'f1@0.5': round(f1_score(y_val, (p_val >= .5).astype(int), zero_division=0), 4)}


# ================================================================== (A) LOSS FUNCTION STUDY
loss_dir = f'{ROOT}/loss_comparison'
os.makedirs(loss_dir, exist_ok=True)
print('=' * 60)
print('(A) LOSS: unweighted BCE vs class-weighted BCE')
print('=' * 60)

rows = []
for name, cw in [('unweighted_bce', None), ('class_weighted_bce', 'balanced')]:
    m = LogisticRegression(class_weight=cw, C=1.0, max_iter=5000, random_state=42)
    m.fit(Xtr, y_train)
    p = m.predict_proba(Xva)[:, 1]
    r = {'loss': name, **headline(p)}
    rows.append(r)
    print(f'{name:20s} PR-AUC {r["pr_auc"]}  prec@0.5 {r["precision@0.5"]}  recall@0.5 {r["recall@0.5"]}  F1 {r["f1@0.5"]}')
loss_df = pd.DataFrame(rows)
loss_df.to_csv(f'{loss_dir}/loss_comparison_metrics.csv', index=False)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Loss function: unweighted BCE vs class-weighted BCE (2025 validation)', fontsize=13)
labels = loss_df['loss'].tolist()
xp = np.arange(len(labels))
# precision vs recall (the trade-off the class weight drives)
ax[0].bar(xp - 0.2, loss_df['precision@0.5'], 0.4, label='precision@0.5', color='#2a9d8f')
ax[0].bar(xp + 0.2, loss_df['recall@0.5'], 0.4, label='recall@0.5', color='#e76f51')
ax[0].set_xticks(xp); ax[0].set_xticklabels(labels, rotation=10); ax[0].set_ylabel('score')
ax[0].set_title('Precision vs Recall @ 0.5'); ax[0].legend()
# PR-AUC (threshold-free)
ax[1].bar(xp, loss_df['pr_auc'], 0.5, color='#264653')
ax[1].axhline(base_rate, color='red', ls='--', lw=1, label=f'no-skill {base_rate:.3f}')
ax[1].set_xticks(xp); ax[1].set_xticklabels(labels, rotation=10); ax[1].set_ylabel('PR-AUC')
ax[1].set_title('PR-AUC'); ax[1].legend()
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{loss_dir}/loss_comparison.png', dpi=120)
plt.close(fig)
print(f'saved -> {loss_dir}/')


# ================================================================== (B) OPTIMIZER STUDY
opt_dir = f'{ROOT}/optimizer'
os.makedirs(opt_dir, exist_ok=True)
print('\n' + '=' * 60)
print('(B) OPTIMIZER: full-batch GD (lbfgs) vs stochastic GD (SGD)')
print('=' * 60)

# To draw a LOSS CURVE we must train epoch-by-epoch and record train & val log-loss
# after each pass over the data. SGDClassifier supports this via partial_fit / warm start.
N_EPOCHS = 60


# partial_fit rejects class_weight='balanced'; precompute the balanced weights as a dict.
_cw = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train.values)
BALANCED_CW = {0: _cw[0], 1: _cw[1]}


def sgd_loss_curve(eta0, lr_schedule='optimal', class_weight=None):
    """Train an SGD logistic model one epoch at a time, recording train/val log-loss."""
    if class_weight is None:
        class_weight = BALANCED_CW
    clf = SGDClassifier(loss='log_loss', penalty='l2', alpha=1.0 / (len(y_train) * 1.0),
                        learning_rate=lr_schedule, eta0=eta0, class_weight=class_weight,
                        random_state=42, warm_start=True, max_iter=1, tol=None)
    tr_curve, va_curve = [], []
    rng = np.random.RandomState(42)
    for _ in range(N_EPOCHS):
        idx = rng.permutation(len(y_train))                 # shuffle each epoch (stochastic)
        clf.partial_fit(Xtr[idx], y_train.values[idx], classes=np.array([0, 1]))
        ptr = clf.predict_proba(Xtr)[:, 1]
        pva = clf.predict_proba(Xva)[:, 1]
        tr_curve.append(log_loss(y_train, ptr))
        va_curve.append(log_loss(y_val, pva))
    return clf, tr_curve, va_curve


# full-batch GD reference: lbfgs converges to the minimum; we show its final loss as a line
gd = LogisticRegression(class_weight='balanced', C=1.0, max_iter=5000, random_state=42).fit(Xtr, y_train)
gd_train_loss = log_loss(y_train, gd.predict_proba(Xtr)[:, 1])
gd_val_loss = log_loss(y_val, gd.predict_proba(Xva)[:, 1])

# SGD with a reasonable learning rate, traced per epoch
sgd_clf, sgd_tr, sgd_va = sgd_loss_curve(eta0=0.01, lr_schedule='constant')

# ---- loss-curve figure ----
fig, ax = plt.subplots(figsize=(9, 6))
ep = np.arange(1, N_EPOCHS + 1)
ax.plot(ep, sgd_tr, color='#2a9d8f', label='SGD train log-loss')
ax.plot(ep, sgd_va, color='#2a9d8f', ls='--', label='SGD validation log-loss')
ax.axhline(gd_train_loss, color='#264653', lw=1.5, label=f'GD (lbfgs) train = {gd_train_loss:.3f}')
ax.axhline(gd_val_loss, color='#264653', ls='--', lw=1.5, label=f'GD (lbfgs) val = {gd_val_loss:.3f}')
ax.set_xlabel('epoch (full pass over training data)')
ax.set_ylabel('log-loss (binary cross-entropy)')
ax.set_title('Optimizer convergence: SGD vs full-batch GD (lbfgs)')
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(f'{opt_dir}/optimizer_loss_curves.png', dpi=120)
plt.close(fig)

# ---- learning-rate sensitivity / stability check ----
lrs = [0.0001, 0.001, 0.01, 0.1, 1.0]
final_val = []
for lr in lrs:
    _, _, va = sgd_loss_curve(eta0=lr, lr_schedule='constant')
    final_val.append(va[-1])
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogx(lrs, final_val, '-o', color='#e76f51')
ax.axhline(gd_val_loss, color='#264653', ls='--', lw=1.2, label=f'GD (lbfgs) val = {gd_val_loss:.3f}')
ax.set_xlabel('SGD learning rate (eta0)')
ax.set_ylabel('final validation log-loss')
ax.set_title('SGD stability: validation loss vs learning rate')
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(f'{opt_dir}/sgd_learning_rate.png', dpi=120)
plt.close(fig)

# ---- optimizer headline metrics ----
p_gd = gd.predict_proba(Xva)[:, 1]
p_sgd = sgd_clf.predict_proba(Xva)[:, 1]
opt_rows = [{'optimizer': 'full_batch_gd_lbfgs', **headline(p_gd)},
            {'optimizer': 'sgd_eta0.01', **headline(p_sgd)}]
pd.DataFrame(opt_rows).to_csv(f'{opt_dir}/optimizer_metrics.csv', index=False)
print(f'GD  (lbfgs): val log-loss {gd_val_loss:.4f}, PR-AUC {headline(p_gd)["pr_auc"]}')
print(f'SGD (eta .01): final val log-loss {sgd_va[-1]:.4f}, PR-AUC {headline(p_sgd)["pr_auc"]}')
print('learning-rate sweep (final val log-loss):')
for lr, v in zip(lrs, final_val):
    print(f'  eta0={lr:<8} -> {v:.4f}')
print(f'saved -> {opt_dir}/')
