"""5단계: 발표에 쓴 수치를 계산해 표와 JSON으로 정리.
출력: results_summary.json, tables/*.csv
  3장   SHAP 워터폴 예시 환자
  8장   데이터·모델 성능
  9장   SHAP 3종 변수별 평균 |SHAP|, 방식 간 환자별 |SHAP| 순위 상관
  11장  대체 방법별 Top/Random/Bottom-K AUSC(K = 0–5), Top > Random 환자 비율
  12장  Top − Random AUSC 차이와 환자 단위 paired bootstrap 95% CI, 12개 조합의 순서
  15장  Interventional SHAP 평균 순위 vs 대체 방법별 평균 민감도 순위, Spearman ρ
  16장  SHAP 3종 × 대체 방법 4종의 변수 순위 Spearman ρ와 환자 bootstrap 95% CI
  보조 지표: 환자별 순위 Spearman, 민감도 ≈ SHAP(R < 0.1) 비율"""
import json
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from core import *

TAB = OUT / 'tables'
KI = CFG['K_init']
_trap = getattr(np, 'trapezoid', None) or np.trapz
r1 = lambda v, k=3: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), k)
pp = lambda v: r1(v * 100, 2)                       # 확률 → %p


def ausc(c, K0=0, K1=KI):
    """곡선 아래 넓이(사다리꼴, K = 0..5) ÷ 5 = 구간 평균 예측 변화량."""
    return _trap(c[:, K0:K1 + 1], dx=1, axis=1) / (K1 - K0)


def topk_summary(per):
    rng = np.random.default_rng(SEED + 9)
    BS = rng.integers(0, N, size=(CFG['n_boot'], N))
    rows = []
    for (t, m), d in per.items():
        a = {s: ausc(d[s]) for s in d}
        r = dict(shap=t, method=m, Top=a['Top'].mean(), Random=a['Random'].mean(), Bottom=a['Bottom'].mean())
        for comp in ['Random', 'Bottom']:
            diff = a['Top'] - a[comp]
            bs = diff[BS].mean(1)
            r[f'dTop-{comp}'] = diff.mean()
            r[f'lo_{comp}'], r[f'hi_{comp}'] = np.percentile(bs, [2.5, 97.5])
        r['pct_Top_gt_Random'] = (a['Top'] > a['Random']).mean()
        mt = d['Top'].mean(0)
        r['dips_Top'] = ' '.join(str(k) for k in range(1, len(mt)) if mt[k] < mt[k - 1])   # 평균 곡선이 줄어든 K
        rows.append(r)
    return pd.DataFrame(rows)


out = {'mode': 'quick' if QUICK else 'full', 'n_explain': int(N)}

# ---------- 8장: 데이터·모델
perf = json.load(open(OUT / 'perf.json'))
out['s08_data_model'] = dict(n=int(len(y)), n_features=int(P), prevalence_pct=r1(y.mean() * 100, 1),
                             trees=perf['trees'], test_auroc=r1(perf['auroc']), test_auprc=r1(perf['auprc']),
                             test_f1=r1(perf['f1']), split=[perf['n_train'], perf['n_val'], perf['n_test']])

# ---------- 3장: 워터폴 예시 (예측확률 45–65% 환자 중 가장 큰 |SHAP|을 가진 환자)
S = pickle.load(open(OUT / 'shap3.pkl', 'rb'))
SH, fx = S['SH'], S['fx']
phiI = SH['interventional']
cand = np.where((fx > 0.45) & (fx < 0.65))[0]
if len(cand) == 0:
    cand = np.argsort(-fx)[:20]
i0 = int(cand[np.argmax(np.abs(phiI[cand]).max(1))])
top7 = np.argsort(-np.abs(phiI[i0]))[:7]
out['s03_waterfall'] = dict(index_in_explain_set=i0, base_pct=pp(S['phi0']), fx_pct=pp(fx[i0]),
                            top7=[dict(feature=FEATURES[j], value=float(XE[i0, j]), shap_pp=pp(phiI[i0, j])) for j in top7],
                            other14_sum_pp=pp(phiI[i0].sum() - phiI[i0, top7].sum()))

# ---------- 9장: SHAP 계산 방식 비교 (배경 Train 10,000명)
SM = pickle.load(open(OUT / 'shap3_matched.pkl', 'rb'))
imp9 = pd.DataFrame({t: np.abs(SM['SH'][t]).mean(0) * 100 for t in SHAP_TYPES}, index=FEATURES)
imp9.round(4).to_csv(TAB / 's09_mean_abs_shap_pp.csv')
rho9 = pd.DataFrame(index=SHAP_TYPES, columns=SHAP_TYPES, dtype=float)
for a_ in SHAP_TYPES:
    for b_ in SHAP_TYPES:
        rho9.loc[a_, b_] = np.nanmean(rho_rows(np.abs(SM['SH'][a_]), np.abs(SM['SH'][b_])))
rho9.round(4).to_csv(TAB / 's09_spearman_between_types.csv')
top5 = {t: list(imp9[t].sort_values(ascending=False).index[:5]) for t in SHAP_TYPES}
out['s09_shap_types'] = dict(
    base_pct=pp(SM['phi0']),
    spearman_per_patient={f'{a_} vs {b_}': r1(rho9.loc[a_, b_], 2) for a_, b_ in
                          [('interventional', 'path-dependent'), ('interventional', 'observational'),
                           ('path-dependent', 'observational')]},
    top3_pp={t: {f: r1(imp9.loc[f, t], 2) for f in imp9[t].sort_values(ascending=False).index[:3]} for t in SHAP_TYPES},
    top5_same_set=len({frozenset(v) for v in top5.values()}) == 1, top5=top5)

# ---------- 11·12장: Top/Random/Bottom-K
tabs = {}
for ties in ['random', 'sorted']:
    f = OUT / f'topk_{ties}.pkl'
    if f.exists():
        df = topk_summary(pickle.load(open(f, 'rb'))['per'])
        df.insert(2, 'knn_ties', ties)
        tabs[ties] = df
summ = pd.concat(tabs.values(), ignore_index=True)
summ.round(6).to_csv(TAB / 's11_s12_topk_ausc.csv', index=False)
main = tabs['random']
row = lambda d, t, m: d[(d.shap == t) & (d.method == m)].iloc[0]
s11 = {}
for m in METHODS:
    g = row(main, 'interventional', m)
    s11[m] = dict(Top=pp(g.Top), Random=pp(g.Random), Bottom=pp(g.Bottom), pct_Top_gt_Random=r1(g.pct_Top_gt_Random * 100, 1),
                  dTop_Random=pp(g['dTop-Random']), CI95=[pp(g.lo_Random), pp(g.hi_Random)])
if 'sorted' in tabs:
    g = row(tabs['sorted'], 'interventional', 'knn')
    s11['knn_sorted_ties'] = dict(Top=pp(g.Top), Random=pp(g.Random), Bottom=pp(g.Bottom),
                                  pct_Top_gt_Random=r1(g.pct_Top_gt_Random * 100, 1), dTop_Random=pp(g['dTop-Random']),
                                  CI95=[pp(g.lo_Random), pp(g.hi_Random)], mean_curve_dips_K=g.dips_Top)
out['s11_s12_topk_interventional_pp'] = s11
out['s12_all_12_combos_Top_gt_Random_gt_Bottom'] = bool(((main.Top > main.Random) & (main.Random > main.Bottom)).all())

# ---------- 15·16장: SHAP 순위 vs 민감도 순위 (1,000명 평균 → 21개 변수 순위)
D = pickle.load(open(OUT / 'sens_random.pkl', 'rb'))['D']
rank = lambda v: pd.Series(v, index=FEATURES).rank(ascending=False)
rs = rank(np.abs(phiI).mean(0))
ranks = pd.DataFrame({'shap_interventional': rs, **{f'sens_{m}': rank(D[m].mean(0)) for m in METHODS}})
ranks.sort_values('shap_interventional').to_csv(TAB / 's15_global_ranks.csv')
out['s15_rank_interventional'] = {
    m: dict(rho=r1(spearmanr(rs, ranks[f'sens_{m}'])[0], 2),
            moved_ge5={f: f'{int(rs[f])} -> {int(ranks.loc[f, "sens_" + m])}' for f in FEATURES
                       if abs(rs[f] - ranks.loc[f, 'sens_' + m]) >= 5}) for m in METHODS}
out['s15_CholCheck_rank'] = dict(shap=int(rs['CholCheck']), **{m: int(ranks.loc['CholCheck', f'sens_{m}']) for m in METHODS})

rng = np.random.default_rng(SEED + 9)
BSr = rng.integers(0, N, size=(CFG['n_boot_rank'], N))
rows16 = []
for t in ['interventional', 'path-dependent', 'observational']:
    a = np.abs(SH[t])
    for m in METHODS:
        pt = spearmanr(a.mean(0), D[m].mean(0))[0]
        A = np.stack([a[b].mean(0) for b in BSr])
        Dm = np.stack([D[m][b].mean(0) for b in BSr])
        ra, rd = rankdata(A, axis=1), rankdata(Dm, axis=1)
        ra -= ra.mean(1, keepdims=True)
        rd -= rd.mean(1, keepdims=True)
        bs = (ra * rd).sum(1) / np.sqrt((ra ** 2).sum(1) * (rd ** 2).sum(1))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows16.append(dict(shap=t, method=m, rho=pt, lo=lo, hi=hi))
t16 = pd.DataFrame(rows16)
t16.round(4).to_csv(TAB / 's16_global_spearman.csv', index=False)
out['s16_global_spearman'] = {t: {m: r1(t16[(t16.shap == t) & (t16.method == m)].rho.iloc[0], 2) for m in METHODS}
                              for t in ['interventional', 'path-dependent', 'observational']}
out['s16_range'] = [r1(t16.rho.min(), 2), r1(t16.rho.max(), 2)]

# ---------- 보조 지표: 환자별 순위 Spearman, 민감도 ≈ SHAP 비율
pat = pd.DataFrame({t: {m: np.nanmean(rho_rows(np.abs(SH[t]), D[m])) for m in METHODS} for t in SHAP_TYPES})
pat.round(4).to_csv(TAB / 'supp_spearman_per_patient.csv')
out['supp_spearman_per_patient'] = {t: {m: r1(v, 2) for m, v in pat[t].items()} for t in pat}
DS = pickle.load(open(OUT / 'sens_random.pkl', 'rb'))['DS']


def eq_share(Dv, phi):
    """R = |Δ + φ| / (|Δ| + |φ|) < 0.1 인 (환자, 변수) 비율. Δ = f(x') − f(x) (부호 있음)."""
    den = np.abs(Dv) + np.abs(phi)
    ok = den > 1e-4
    return np.nanmean(np.where(ok, (np.abs(Dv + phi) / np.where(ok, den, 1)) < 0.1, np.nan)) * 100


out['supp_pct_sensitivity_close_to_shap_R_lt_0.1'] = {m: r1(eq_share(DS[m], phiI), 1) for m in METHODS}

json.dump(out, open(OUT / 'results_summary.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
