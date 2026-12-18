"""4단계 (11·12장): Top-K / Bottom-K / Random-K 누적 대체. SHAP 3종(shap3.pkl) × 대체 방법 4종.
  Top-K    : 환자별 |SHAP| 큰 순서로 앞 K개 변수를 함께 대체 (|SHAP| 동점은 고정 난수로 순서 결정)
  Bottom-K : |SHAP| 작은 순서로 K개
  Random-K : 환자별 무작위 순열 10개 평균 (SHAP 종류 간 공유)
  예측 변화량 = mean_b | f(x) − f(x') |
출력: topk_{ties}.pkl  per[(shap, method)][strategy] = (N, P+1) 배열, [:, K] = 앞 K개 대체 시 예측 변화량
예) python s4_topk.py                                   # 주 분석 (k-NN 동점 무작위)
    python s4_topk.py --knn-ties sorted --methods knn   # k-NN 동점 순서대로 선택 (11·12장 k-NN 곡선)"""
import argparse
import pickle
import time

import numpy as np

from core import *

ap = argparse.ArgumentParser()
ap.add_argument('--knn-ties', default='random', choices=['random', 'sorted'])
ap.add_argument('--methods', nargs='+', default=METHODS, choices=METHODS)
a = ap.parse_args()

b5 = booster(5)
fp, fm = make_f(b5)
S = pickle.load(open(OUT / 'shap3.pkl', 'rb'))
fx = S['fx']
TYPES = SHAP_TYPES
pert = Perturber(XE, SEED + 2, knn_ties=a.knn_ties)
rng = np.random.default_rng(SEED + 3)
RR = CFG['R_random']
rand_perms = np.argsort(rng.random((N, RR, P)), axis=-1)
tie = rng.random((N, P))


def prefix(orders):
    """(..., P) 순서 → (..., P, P) 마스크. [K-1] = 앞 K개 변수가 True."""
    pos = np.argsort(orders, axis=-1)
    return np.arange(P)[:, None] >= pos[..., None, :]


ORD = {}
for t in TYPES:
    top = np.lexsort((tie, -np.abs(S['SH'][t])), axis=-1)
    ORD[t] = (top, top[:, ::-1])
nT = len(TYPES)
per = {(t, m): {s: np.zeros((N, P + 1)) for s in ['Top', 'Bottom', 'Random']} for t in TYPES for m in a.methods}
t0 = time.time()
for i in range(N):
    blocks = []
    for t in TYPES:
        blocks += [prefix(ORD[t][0][i]), prefix(ORD[t][1][i])]
    blocks.append(prefix(rand_perms[i]).reshape(RR * P, P))
    masks = np.concatenate(blocks, 0)                       # (2·nT·P + RR·P, P)
    for m in a.methods:
        Z = pert.apply(i, masks, m)
        d = np.abs(fp(Z.reshape(-1, P)).reshape(len(masks), -1) - fx[i]).mean(1)
        for k, t in enumerate(TYPES):
            per[(t, m)]['Top'][i, 1:] = d[2 * k * P:(2 * k + 1) * P]
            per[(t, m)]['Bottom'][i, 1:] = d[(2 * k + 1) * P:(2 * k + 2) * P]
            per[(t, m)]['Random'][i, 1:] = d[2 * nT * P:].reshape(RR, P).mean(0)
    if i % 100 == 0:
        print(i, f'{time.time()-t0:.0f}s', flush=True)
pickle.dump(dict(per=per, TYPES=TYPES, knn_ties=a.knn_ties), open(OUT / f'topk_{a.knn_ties}.pkl', 'wb'))
