"""1단계 (8장): 데이터 분할(Train/Val/Test = 70/15/15, 층화) + XGBoost 학습 + 설명 대상 Test 1,000명 층화 추출.
출력: split.npz, xgb_d5.joblib, perf.json"""
import json

import joblib
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

from config import *

X, y, FEATURES = load_data()
idx = np.arange(len(y))
tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
print('n train/val/test', len(tr), len(va), len(te),
      '| prevalence', y[tr].mean().round(4), y[va].mean().round(4), y[te].mean().round(4))
ev_te = te[train_test_split(np.arange(len(te)), train_size=CFG['n_explain'], stratify=y[te], random_state=SEED)[0]]
np.savez(OUT / 'split.npz', tr=tr, va=va, te=te, ev_te=ev_te)

# n_jobs=2 고정: hist 방식은 스레드 수에 따라 부동소수점 합산 순서가 달라질 수 있어 원 실험과 같게 둔다
m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.1, max_depth=5, subsample=1.0, colsample_bytree=1.0,
                      eval_metric='logloss', early_stopping_rounds=50, random_state=SEED, n_jobs=2, tree_method='hist')
m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
p_va, p_te = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
pr, rc, th = precision_recall_curve(y[va], p_va)
f = 2 * pr * rc / (pr + rc + 1e-12)
thr = th[np.argmax(f[:-1])]                          # F1 최대 임계값은 Validation에서 정함
perf = dict(n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)), n_explain=int(len(ev_te)),
            prevalence=float(y.mean()), trees=int(m.best_iteration + 1),
            auroc=float(roc_auc_score(y[te], p_te)), auprc=float(average_precision_score(y[te], p_te)),
            f1=float(f1_score(y[te], p_te >= thr)), f1_threshold=float(thr))
print({k: round(v, 3) if isinstance(v, float) else v for k, v in perf.items()})
joblib.dump(m, OUT / 'xgb_d5.joblib')
json.dump(perf, open(OUT / 'perf.json', 'w'), indent=1)
