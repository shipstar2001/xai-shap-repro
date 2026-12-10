"""학습 이후 단계가 공유하는 객체: 분할, 모델, SHAP 기준 표본(BG), k-NN 참조 표본(POOL), 변수 대체기(Perturber)."""
import joblib
import numpy as np

from config import *

X, y, FEATURES = load_data()
P = len(FEATURES)
IS_BIN = np.array([f in BINARY for f in FEATURES])
_sp = np.load(OUT / 'split.npz')
tr, ev = _sp['tr'], _sp['ev_te']          # Train 인덱스, 설명 대상(Test 층화 1,000명) 인덱스


def booster(depth=5):
    """조기 종료 최적 반복까지만 자른 부스터 (TreeExplainer가 남은 트리를 쓰지 않도록)."""
    m = joblib.load(OUT / f'xgb_d{depth}.joblib')
    b = m.get_booster()[: m.best_iteration + 1]
    b.set_param({'nthread': CFG['n_threads_predict']})
    return b


def make_f(b):
    """fp: 양성(당뇨·전당뇨) 예측확률, fm: 로그오즈(margin)."""
    fp = lambda Z: b.inplace_predict(np.ascontiguousarray(Z, dtype=np.float64))
    fm = lambda Z: b.inplace_predict(np.ascontiguousarray(Z, dtype=np.float64), predict_type='margin')
    return fp, fm


_rng0 = np.random.default_rng(SEED)
BG = X[tr][_rng0.choice(len(tr), CFG['n_bg'], replace=False)]          # SHAP 기준 표본 100명 (기준값 15.4%)
POOL = X[tr][_rng0.choice(len(tr), CFG['n_ref_pool'], replace=False)]  # k-NN 대체용 참조 표본 20,000명
MU, SD = X[tr].mean(0), X[tr].std(0)                                   # 표준화 거리, 노이즈 크기에 사용
LO, HI = X[tr].min(0), X[tr].max(0)
REP = np.median(X[tr], axis=0)                                         # 대표값: 수치·순서형은 중앙값
for _j in np.where(IS_BIN)[0]:
    REP[_j] = 1.0 if X[tr][:, _j].mean() >= 0.5 else 0.0              # 이진형은 최빈값
XE = X[ev]
N = len(ev)


class Perturber:
    """변수 대체기.

    공통 난수: (환자 i, 반복 b)마다 노이즈 값과 k-NN 이웃 순위를 미리 고정해 두어,
    Top/Bottom/Random-K와 SHAP 종류가 같은 난수로 비교되게 한다.

    knn_ties: k-NN에서 거리가 같은 이웃을 고르는 방식
      'random' = 환자별 고정 난수로 동점을 무작위로 나눔 (민감도, AUSC 요약표의 주 분석)
      'sorted' = argpartition 결과 순서 그대로 (팀 원래 코드 방식, 11·12장의 k-NN 곡선)
    """

    def __init__(self, Xt, seed, knn_ties='random'):
        assert knn_ties in ('random', 'sorted')
        r = np.random.default_rng(seed)
        B = CFG['B']
        self.X, self.n, self.knn_ties = Xt, len(Xt), knn_ties
        self.pool_z = (POOL - MU) / SD
        self.X_z = (Xt - MU) / SD
        # 아래 한 줄은 발표에서 뺀 '주변분포 대체'용 난수다. 쓰지 않지만, 뒤따르는 난수열을
        # 원 실험과 같게 유지하려고 같은 순서로 뽑아 둔다 (지우면 노이즈·k-NN 결과가 달라짐).
        _ = r.integers(0, len(POOL), size=(self.n, B))
        g = r.normal(0, 1, size=(self.n, B, P)) * (CFG['noise_sd_frac'] * SD)
        noisy = np.clip(np.round(Xt[:, None, :] + g), LO, HI)
        flip = r.random((self.n, B, P)) < CFG['noise_flip_p']
        flipped = np.where(flip, 1.0 - Xt[:, None, :], Xt[:, None, :])
        self.noise_vals = np.where(IS_BIN[None, None, :], flipped, noisy)
        self.knn_rank = r.integers(0, CFG['knn_k'], size=(self.n, B))         # 10명 중 몇 번째 이웃을 쓸지
        self.knn_fallback = r.integers(0, len(POOL), size=(self.n, B))         # 조건 변수가 하나도 없을 때

    def knn_rows(self, i, masks):
        """masks (M, P), True = 바꿀 변수. 바꾸지 않는 변수만으로 표준화 거리를 재서
        가까운 10명을 찾고, 미리 정한 순위의 이웃 행 번호 (M, B)를 반환한다."""
        cond = (~masks).astype(np.float64)
        d2 = ((self.pool_z - self.X_z[i]) ** 2) @ cond.T
        if self.knn_ties == 'random':
            d2 = d2 + 1e-7 * np.random.default_rng(SEED + 500 + i).random(len(POOL))[:, None]
        k = CFG['knn_k']
        nn = np.argpartition(d2, k, axis=0)[:k]
        order = np.take_along_axis(d2, nn, axis=0).argsort(axis=0, kind='stable')
        nn = np.take_along_axis(nn, order, axis=0)
        rows = nn[self.knn_rank[i]].T.copy()
        rows[cond.sum(1) == 0] = self.knn_fallback[i]          # 21개를 모두 바꿀 때는 무작위 참조 행
        return rows

    def apply(self, i, masks, method):
        """환자 i에 대해 masks 각 행의 변수 집합을 대체한 입력. 반환 (M, b, P)."""
        x = self.X[i]
        if method == 'zero':
            return np.where(masks, 0.0, x)[:, None, :]
        if method == 'representative':
            return np.where(masks, REP, x)[:, None, :]
        if method == 'noise':
            return np.where(masks[:, None, :], self.noise_vals[i][None], x)
        if method == 'knn':          # 바꿀 변수 전체를 같은 이웃 한 명의 값으로
            return np.where(masks[:, None, :], POOL[self.knn_rows(i, masks)], x)
        raise ValueError(method)
