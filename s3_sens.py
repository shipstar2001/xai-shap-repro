"""3단계 (14–16장): 단일 변수 민감도.
  민감도_ij = mean_b | f(x_i) − f(x_i에서 변수 j만 대체) |   (0·대표값은 b = 1, 노이즈·k-NN은 B = 10회 평균)
출력: sens_{ties}.pkl  (D: 절댓값 평균, DS: 부호 있는 평균 f(x') − f(x))
예) python s3_sens.py                      # 주 분석: k-NN 동점 무작위 분리
    python s3_sens.py --knn-ties sorted    # k-NN 동점 순서대로 선택 (참고)"""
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
fx = fp(XE)
pert = Perturber(XE, SEED + 2, knn_ties=a.knn_ties)
single = np.eye(P, dtype=bool)                       # 행 j = 변수 j 하나만 바꿈
D, DS = {}, {}
for m in a.methods:
    t = time.time()
    out, outs = np.zeros((N, P)), np.zeros((N, P))
    for i in range(N):
        Z = pert.apply(i, single, m)                 # (P, b, P)
        d = fp(Z.reshape(-1, P)).reshape(P, -1) - fx[i]
        out[i], outs[i] = np.abs(d).mean(1), d.mean(1)
    D[m], DS[m] = out, outs
    print(f'{m:15s} {time.time()-t:4.0f}s  mean |Δp| {out.mean():.4f}', flush=True)
pickle.dump(dict(D=D, DS=DS, fx=fx, knn_ties=a.knn_ties), open(OUT / f'sens_{a.knn_ties}.pkl', 'wb'))
