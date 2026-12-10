"""2단계: SHAP 3종 (확률 척도). 3·8·11·12·15·16장에 쓰는 SHAP 값.
  interventional : Permutation SHAP, 순열 25쌍(정순·역순). 빠진 변수는 기준 표본 BG(Train 100명) 값으로 바꿔 평균.
                   기준값 E[f(X)] = BG 100명의 평균 예측확률 (15.4%).
  observational  : k-NN 조건부 근사(Aas 방식). 아는 변수 x_S는 고정하고, 나머지는 x_S만으로 거리를 잰
                   이웃 50명(후보 Train 10,000명)의 값으로 채움. 빈 조합 = 기준값, 전체 조합 = f(x).
  path-dependent : TreeSHAP(tree_path_dependent, 로그오즈) → 환자별 할선 기울기로 확률 척도로 환산.
※ 9장(SHAP 계산 방식 비교)은 배경 표본을 Train 10,000명으로 맞춘 s2b_shap_matched.py 결과를 쓴다.
출력: shap3.pkl"""
import pickle
import time

import numpy as np
import shap

from core import *

b5 = booster(5)
fp, fm = make_f(b5)
fx = fp(XE)
phi0 = fp(BG).mean()
R = CFG['perm_pairs']


def perms_for(i, seed=1000):
    """환자 i의 순열 25쌍. interventional·observational이 같은 순열을 쓴다."""
    r = np.random.default_rng(seed + i)
    ps = [r.permutation(P) for _ in range(R)]
    return ps + [p[::-1] for p in ps]


def masks_from(perms):
    """(순열 수, P+1, P) 불리언. [q, k] = 순열 q에서 앞 k개 변수를 아는 조합. True = x 값 사용."""
    M = np.zeros((len(perms), P + 1, P), bool)
    for q, p in enumerate(perms):
        for k in range(P):
            M[q, k + 1:, p[k]] = True
    return M


def accumulate(v, perms):
    """가치함수 v (순열 수, P+1)에서 변수별 한계기여 평균."""
    phi = np.zeros(P)
    for q, p in enumerate(perms):
        phi[p] += np.diff(v[q])
    return phi / len(perms)


if __name__ == '__main__':
    # ---- interventional (permutation)
    t = time.time()
    PHI_I = np.zeros((N, P))
    for i in range(N):
        perms = perms_for(i)
        M = masks_from(perms)
        Z = np.where(M[:, :, None, :], XE[i], BG[None, None]).reshape(-1, P)
        v = fp(Z).reshape(len(perms), P + 1, -1).mean(-1)
        PHI_I[i] = accumulate(v, perms)
    print('interventional', f'{time.time()-t:.0f}s', '| additivity err', f'{np.abs(phi0 + PHI_I.sum(1) - fx).max():.1e}',
          flush=True)

    # ---- observational (k-NN conditional)
    t = time.time()
    rp = np.random.default_rng(SEED + 7)
    OP = X[tr][rp.choice(len(tr), CFG['obs_pool'], replace=False)]      # 후보 Train 10,000명
    OPz, XEz = (OP - MU) / SD, (XE - MU) / SD
    K = CFG['obs_k']
    PHI_O = np.zeros((N, P))
    for i in range(N):
        perms = perms_for(i)
        Mf = masks_from(perms).reshape(-1, P)
        d2 = ((OPz - XEz[i]) ** 2) @ Mf.T.astype(float)        # (후보, 조합) 표준화 거리, 아는 변수만
        d2 = d2 + 1e-9 * rp.random(d2.shape)                    # 동점 무작위 분리
        nn = np.argpartition(d2, K, axis=0)[:K].T               # (조합, 50)
        Z = np.where(Mf[:, None, :], XE[i], OP[nn])             # (조합, 50, P)
        v = fp(Z.reshape(-1, P)).reshape(len(perms), P + 1, K).mean(-1)
        v[:, 0] = phi0                                          # 빈 조합 = 기준값 (BG 100명 평균)
        v[:, -1] = fx[i]                                        # 전체 조합 = f(x)
        PHI_O[i] = accumulate(v, perms)
        if i % 200 == 0:
            print(' observational', i, f'{time.time()-t:.0f}s', flush=True)
    print('observational', f'{time.time()-t:.0f}s', flush=True)

    # ---- tree path-dependent
    ex = shap.TreeExplainer(b5, feature_perturbation='tree_path_dependent')
    PL = np.asarray(ex.shap_values(XE))
    m0 = float(np.atleast_1d(ex.expected_value)[0])
    mx = fm(XE)
    sig = lambda z: 1 / (1 + np.exp(-z))
    assert np.allclose(m0 + PL.sum(1), mx, atol=1e-4)
    scale = (sig(mx) - sig(m0)) / (mx - m0)                    # 환자별 (확률 차 / 로그오즈 차)
    PHI_P = PL * scale[:, None]
    print('path-dependent base prob', sig(m0).round(4), '| BG mean prob', phi0.round(4))

    pickle.dump(dict(fx=fx, phi0=phi0, SH={'interventional': PHI_I, 'observational': PHI_O, 'path-dependent': PHI_P},
                     PL=PL, m0=m0), open(OUT / 'shap3.pkl', 'wb'))
