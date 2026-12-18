"""2b단계 (9장): 배경 표본을 Train 10,000명으로 통일한 SHAP 3종 비교.
  interventional : TreeSHAP 정확 계산(interventional, model_output='probability'),
                   배경 = Observational 후보와 같은 Train 10,000명 (기준값 = 그 10,000명의 평균 예측, 13.9%)
  observational  : s2_shap.py와 같은 이웃 50명 근사. 빈 조합의 기준값은 같은 10,000명 평균
  path-dependent : s2_shap.py와 같음 (배경 표본 없이 학습 데이터 cover 사용)
기준값 v(∅)만 바꾸면 각 순열에서 첫 번째로 들어오는 변수의 한계기여만 −δ 만큼 바뀌므로,
observational은 다시 계산하지 않고 그 몫을 정확히 빼 준다 (전체 재계산과 수학적으로 같음).
출력: shap3_matched.pkl"""
import pickle
import time
import warnings

import numpy as np
import shap

from core import *
from s2_shap import perms_for

warnings.filterwarnings('ignore')
b5 = booster(5)
fp, fm = make_f(b5)
S = pickle.load(open(OUT / 'shap3.pkl', 'rb'))
SH, fx = S['SH'], S['fx']

i_op = np.random.default_rng(SEED + 7).choice(len(tr), CFG['obs_pool'], replace=False)   # s2와 같은 10,000명
OP = X[tr][i_op]

# ---- interventional TreeSHAP, 배경 10,000명
# shap의 TreeExplainer(data=배열)는 배경이 100행을 넘으면 100행만 뽑아 쓰므로 Independent masker로 전체를 지정한다
t = time.time()
ex = shap.TreeExplainer(b5, data=shap.maskers.Independent(OP, max_samples=len(OP)),
                        feature_perturbation='interventional', model_output='probability')
PHI_I = np.asarray(ex.shap_values(XE))
base = float(fp(OP).mean())
print('interventional TreeSHAP (BG 10,000)', f'{time.time()-t:.0f}s', '| base', round(base * 100, 2), '%',
      '| additivity err', f'{np.abs(base + PHI_I.sum(1) - fx).max():.1e}', flush=True)

# ---- observational: v(∅)를 15.4%(BG 100명) → 13.9%(같은 10,000명)로
delta = base - S['phi0']
PHI_O = SH['observational'].copy()
for i in range(N):
    ps = perms_for(i)
    cnt = np.bincount([p[0] for p in ps], minlength=P)
    PHI_O[i] -= delta * cnt / len(ps)
print('observational additivity err', f'{np.abs(base + PHI_O.sum(1) - fx).max():.1e}')

pickle.dump(dict(fx=fx, phi0=base, SH={'interventional': PHI_I, 'observational': PHI_O, 'path-dependent': SH['path-dependent']},
                 note='Interventional: TreeSHAP exact, background = Train 10,000; Observational: same pool, v(empty) = pool mean'),
            open(OUT / 'shap3_matched.pkl', 'wb'))
