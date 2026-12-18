"""공통 설정과 데이터 로드.

환경변수 XAI_QUICK=1 이면 설명 대상을 100명으로 줄여 코드가 끝까지 도는지만 빠르게 점검한다
(결과는 out_quick/ 에 저장, 표본이 작아 전체 실행과 수치가 다름).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
QUICK = os.environ.get('XAI_QUICK', '0') == '1'
OUT = ROOT / ('out_quick' if QUICK else 'out')
OUT.mkdir(exist_ok=True)
(OUT / 'tables').mkdir(exist_ok=True)
(OUT / 'figures').mkdir(exist_ok=True)
DATA_CACHE = ROOT / 'data' / 'cdc_diabetes_891.pkl'

SEED = 42
CFG = dict(
    seed=SEED,
    n_explain=100 if QUICK else 1000,      # Test에서 층화 추출하는 설명 대상 수
    n_bg=100,                              # SHAP 기준(배경) 표본: Train 무작위 100명
    n_ref_pool=20000,                      # k-NN 대체에서 이웃을 찾는 참조 표본: Train 20,000명
    B=10,                                  # 무작위가 들어가는 대체(노이즈, k-NN)의 반복 수
    knn_k=10,                              # k-NN 대체: 가장 가까운 10명 중 1명을 무작위로 선택
    noise_sd_frac=0.5,                     # 노이즈: 수치·순서형에 N(0, (0.5·SD)^2) 더한 뒤 반올림·범위 제한
    noise_flip_p=0.3,                      # 노이즈: 이진형은 30% 확률로 0↔1 반전
    R_random=10,                           # Random-K: 환자별 무작위 순열 10개 평균
    K_init=5,                              # AUSC 구간: K = 0..5
    n_boot=200 if QUICK else 2000,         # Top-K 차이의 환자 단위 paired bootstrap 횟수
    n_boot_rank=200 if QUICK else 1000,    # 변수 순위 Spearman의 환자 bootstrap 횟수 (16장)
    perm_pairs=25,                         # Permutation SHAP: 순열 25쌍 (정순·역순 antithetic)
    obs_k=50, obs_pool=10000,              # Observational SHAP: 후보 Train 10,000명 중 이웃 50명
    n_threads_predict=max(1, os.cpu_count() or 1),
)

BINARY = ['HighBP', 'HighChol', 'CholCheck', 'Smoker', 'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits',
          'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'DiffWalk', 'Sex']
METHODS = ['zero', 'representative', 'noise', 'knn']          # 발표의 대체 방법 4종 (0 / 대표값 / 노이즈 / k-NN)
SHAP_TYPES = ['interventional', 'observational', 'path-dependent']


def load_data():
    """UCI CDC Diabetes Health Indicators (id 891). 처음 한 번만 내려받아 data/에 저장한다."""
    DATA_CACHE.parent.mkdir(exist_ok=True)
    if not DATA_CACHE.exists():
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=891)
        df = pd.concat([d.data.features, d.data.targets], axis=1)
        df.to_pickle(DATA_CACHE)
    df = pd.read_pickle(DATA_CACHE)
    assert df.shape == (253680, 22), df.shape
    y = df['Diabetes_binary'].values.astype(int)
    X = df.drop(columns=['Diabetes_binary'])
    return X.values.astype(np.float64), y, list(X.columns)


def rho_rows(A, Bm):
    """행(환자)마다 Spearman 상관. 동점은 평균 순위, 한쪽이 상수면 NaN."""
    from scipy.stats import rankdata
    ra, rb = rankdata(A, axis=1), rankdata(Bm, axis=1)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (ra * rb).sum(1) / den, np.nan)
