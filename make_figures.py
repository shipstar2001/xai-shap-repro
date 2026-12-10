"""6단계: 발표에 들어간 그림을 다시 그림 (영문 라벨, Times 계열 글꼴, Okabe–Ito 색).
출력: out/figures/  (PNG 300 dpi + PDF)
  fig03_waterfall          3장  SHAP 워터폴 예시
  fig08_beeswarm           8장  Interventional SHAP 요약 (Test 1,000명)
  fig09_shap_types         9장  (a) 변수별 평균 |SHAP|  (b) 방식 간 환자별 순위 상관
  fig11_topk_strategies    11장 대체 방법별 Top/Random/Bottom-K 곡선
  fig12_topk_methods       12장 (a) 대체 방법별 Top-K 곡선  (b) Top − Random AUSC 차이
  fig15_rank_slopes        15장 Interventional SHAP 순위 vs 민감도 순위
  fig16_global_spearman    16장 SHAP 3종 × 대체 방법 4종 순위 Spearman
11·12장의 k-NN 곡선은 팀 원래 코드와 같은 동점 처리(sorted)를 쓴다 (topk_sorted.pkl이 없으면 random)."""
import json
import pickle
import warnings

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from core import FEATURES, METHODS, OUT, P, XE, N, rho_rows

warnings.filterwarnings('ignore')
FIG = OUT / 'figures'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'savefig.dpi': 300, 'figure.dpi': 150})
MC = {'knn': '#56B4E9', 'noise': '#009E73', 'representative': '#E69F00', 'zero': '#D55E00'}
ML = {'knn': 'k-NN', 'noise': 'Noise', 'representative': 'Median/mode', 'zero': 'Zero'}
MK = {'knn': 's', 'noise': '^', 'representative': 'D', 'zero': 'v'}
TC = {'interventional': '#0072B2', 'path-dependent': '#CC79A7', 'observational': '#E69F00'}
TL = {'interventional': 'Interventional', 'path-dependent': 'Tree path-dependent', 'observational': 'Observational'}
SC = {'Top': '#0072B2', 'Random': '#E69F00', 'Bottom': '#009E73'}
SM_ = {'Top': 'o', 'Random': 's', 'Bottom': '^'}
KK = np.arange(P + 1)


def save(fig, name):
    for e in ('png', 'pdf'):
        fig.savefig(FIG / f'{name}.{e}', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('saved', name)


def band(ax, arr, color, label=None, marker=None):
    """평균 곡선 ± 1.96 SE (환자 간)."""
    m = arr.mean(0) * 100
    se = arr.std(0, ddof=1) / np.sqrt(len(arr)) * 100
    ax.fill_between(KK, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.22, lw=0)
    ax.plot(KK, m, color=color, lw=1.0, marker=marker, ms=2.6, label=label)


S = pickle.load(open(OUT / 'shap3.pkl', 'rb'))
SH, fx, phiI = S['SH'], S['fx'], S['SH']['interventional']
R = json.load(open(OUT / 'results_summary.json', encoding='utf-8'))

# ---------- 3장: 워터폴
i0 = R['s03_waterfall']['index_in_explain_set']
v_ = phiI[i0] * 100
top7 = np.argsort(-np.abs(v_))[:7]
fmt = lambda z: str(int(z)) if float(z).is_integer() else f'{z:g}'
labels = [f'{FEATURES[j]} = {fmt(XE[i0, j])}' for j in top7] + [f'{P - 7} other features']
vals = list(v_[top7]) + [v_.sum() - v_[top7].sum()]
base, fxi = S['phi0'] * 100, fx[i0] * 100
fig, ax = plt.subplots(figsize=(4.6, 3.0))
left, cur = np.zeros(len(vals)), base
for k in range(len(vals) - 1, -1, -1):          # 아래(기타 변수)부터 기준값에서 쌓아 올라감
    left[k] = cur
    cur += vals[k]
yy = np.arange(len(vals))[::-1]
span = max(fxi, base, *(left + np.array(vals))) - min(base, *(left + np.array(vals)), fxi)
for k, (l_, w_) in enumerate(zip(left, vals)):
    c = '#FF0051' if w_ > 0 else '#008BFB'
    ax.barh(yy[k], w_, left=l_, height=0.6, color=c)
    txt = f'{w_:+.1f}'.replace('-', '−')
    if abs(w_) > 0.12 * span:
        ax.text(l_ + w_ / 2, yy[k], txt, ha='center', va='center', color='white', fontsize=7)
    else:
        ax.text(max(l_, l_ + w_) + 0.01 * span, yy[k], txt, ha='left', va='center', fontsize=7)
for xv, lab_, ha in [(base, f'$E[f(X)]$ = {base:.1f}', 'left'), (fxi, f'$f(x)$ = {fxi:.1f}', 'right')]:
    ax.axvline(xv, color='0.4', lw=0.6, ls='--')
    ax.text(xv, len(vals) - 0.35, lab_, ha=ha, va='bottom', fontsize=7)
ax.set_yticks(yy, labels)
ax.set_ylim(-0.6, len(vals) - 0.1)
_ends = np.concatenate([left, left + np.array(vals), [base, fxi]])
ax.set_xlim(_ends.min() - 0.05 * span, _ends.max() + 0.05 * span)
ax.set_xlabel('Predicted probability (%)')
save(fig, 'fig03_waterfall')

# ---------- 8장: beeswarm
e = shap.Explanation(values=phiI, base_values=np.full(N, S['phi0']), data=XE, feature_names=FEATURES)
shap.plots.beeswarm(e, max_display=P, show=False, plot_size=(4.6, 5.0))
fig = plt.gcf()
for ax in fig.axes:                                  # shap이 13pt로 고정한 글자 크기를 다른 그림과 맞춤
    ax.tick_params(labelsize=7)
    ax.yaxis.label.set_size(8)
fig.axes[0].set_xlabel('SHAP value (probability units)', fontsize=8)
fig.axes[0].set_title(f'XGBoost | Interventional SHAP, test inputs (n={N:,})', fontsize=8)
save(fig, 'fig08_beeswarm')

# ---------- 9장: SHAP 3종 (배경 맞춤 버전)
SM = pickle.load(open(OUT / 'shap3_matched.pkl', 'rb'))['SH']
TY9 = ['interventional', 'path-dependent', 'observational']
imp = pd.DataFrame({t: np.abs(SM[t]).mean(0) * 100 for t in TY9}, index=FEATURES)
imp = imp.sort_values('interventional', ascending=False)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw=dict(width_ratios=[1.55, 1]))
yy = np.arange(len(imp))[::-1]
a1.hlines(yy, imp.min(1), imp.max(1), color='0.8', lw=0.8, zorder=1)
for t, mk in zip(TY9, ['o', 'D', 's']):
    a1.scatter(imp[t], yy, s=10, marker=mk, color=TC[t], label=TL[t], zorder=2)
a1.set_yticks(yy, imp.index)
a1.set_xlabel('Mean |SHAP| (percentage points)')
a1.legend(loc='lower right')
a1.text(-0.30, 1.0, '(a)', transform=a1.transAxes, fontweight='bold', fontsize=9)
M9 = np.array([[np.nanmean(rho_rows(np.abs(SM[a]), np.abs(SM[b]))) for b in TY9] for a in TY9])
im = a2.imshow(M9, cmap='Blues', vmin=0.5, vmax=1.0)
lab = ['Interv.', 'Path-dep.', 'Observ.']
a2.set_xticks(range(3), lab)
a2.set_yticks(range(3), lab)
for i in range(3):
    for j in range(3):
        a2.text(j, i, f'{M9[i, j]:.2f}', ha='center', va='center', color='white' if M9[i, j] > 0.85 else 'black', fontsize=8)
for s_ in a2.spines.values():
    s_.set_visible(True)
cb = fig.colorbar(im, ax=a2, fraction=0.046, pad=0.04)
cb.set_label("Mean per-patient Spearman's ρ", fontsize=7)
a2.text(-0.25, 1.05, '(b)', transform=a2.transAxes, fontweight='bold', fontsize=9)
fig.tight_layout()
save(fig, 'fig09_shap_types')

# ---------- 11·12장: Top-K
per = pickle.load(open(OUT / 'topk_random.pkl', 'rb'))['per']
fs = OUT / 'topk_sorted.pkl'
per_s = pickle.load(open(fs, 'rb'))['per'] if fs.exists() else per
curve = lambda m, s: (per_s if m == 'knn' else per)[('interventional', m)][s]
ORDER11 = ['zero', 'representative', 'noise', 'knn']
fig, axs = plt.subplots(2, 2, figsize=(5.2, 3.8), sharex=True, sharey=True)
for ax, m in zip(axs.ravel(), ORDER11):
    ax.axvspan(0, 5, color='0.92', lw=0)
    for s in ['Top', 'Random', 'Bottom']:
        band(ax, curve(m, s), SC[s], f'{s}-$K$', SM_[s])
    ax.set_title(ML[m])
    ax.set_xlim(0, P)
    ax.set_ylim(0, 20)
fig.supxlabel('Number of replaced features, $K$', fontsize=8)
fig.supylabel(r'Mean $|\Delta p|$ (pp)', fontsize=8)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.96))
save(fig, 'fig11_topk_strategies')

summ = pd.read_csv(OUT / 'tables' / 's11_s12_topk_ausc.csv')
main = summ[(summ.shap == 'interventional') & (summ.knn_ties == 'random')].set_index('method')
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1.3, 1]))
a1.axvspan(0, 5, color='0.92', lw=0)
for m in ['zero', 'representative', 'noise', 'knn']:
    band(a1, curve(m, 'Top'), MC[m], ML[m], MK[m])
a1.set_xlim(0, P)
a1.set_xticks([0, 5, 10, 15, 20])
a1.set_ylim(0, None)
a1.set_xlabel('Number of replaced features, $K$ (Top-$K$)')
a1.set_ylabel(r'Mean $|\Delta p|$ (pp)')
a1.legend(loc='lower right', ncol=2)
a1.text(-0.12, 1.02, '(a)', transform=a1.transAxes, fontweight='bold', fontsize=9)
ORD12 = ['zero', 'representative', 'noise', 'knn']
for k, m in enumerate(ORD12):
    g = main.loc[m]
    v, lo, hi = g['dTop-Random'] * 100, g.lo_Random * 100, g.hi_Random * 100
    a2.errorbar(v, -k, xerr=[[v - lo], [hi - v]], fmt=MK[m], color=MC[m], ms=6, ecolor='black', elinewidth=0.8, capsize=2.5)
a2.set_yticks(-np.arange(4), [ML[m] for m in ORD12])
a2.set_ylim(-3.6, 0.6)
a2.set_xlim(0, 7.5)
a2.set_xlabel(r'$\Delta$AUSC, Top-$K$ − Random-$K$ (pp)')
a2.text(-0.35, 1.02, '(b)', transform=a2.transAxes, fontweight='bold', fontsize=9)
fig.tight_layout()
save(fig, 'fig12_topk_methods')

# ---------- 15장: 순위 비교 (Interventional SHAP 평균 순위 vs 평균 민감도 순위)
rk = pd.read_csv(OUT / 'tables' / 's15_global_ranks.csv', index_col=0)
ORD15 = ['knn', 'noise', 'representative', 'zero']
fig, axs = plt.subplots(1, 4, figsize=(7.0, 3.6), sharey=True)
for k, (ax, m) in enumerate(zip(axs, ORD15)):
    rho = R['s15_rank_interventional'][m]['rho']
    for f in rk.index:
        a_, b_ = rk.loc[f, 'shap_interventional'], rk.loc[f, f'sens_{m}']
        big = abs(a_ - b_) >= 5
        ax.plot([0, 1], [a_, b_], color=MC[m] if big else '0.75', lw=1.3 if big else 0.6, zorder=3 if big else 1)
        ax.scatter([0, 1], [a_, b_], s=5, color=MC[m] if big else '0.55', zorder=4)
        if big:
            ax.text(1.04, b_, f.replace('Consump', ''), va='center', fontsize=5.5)
    ax.set_xlim(-0.1, 1.6)
    ax.set_xticks([0, 1], ['SHAP', 'Sens.'])
    ax.set_title(f'{ML[m]}\nρ = {rho:.2f}')
    ax.spines[['left', 'bottom']].set_visible(False)
    ax.tick_params(length=0)
axs[0].set_ylim(P + 0.5, 0.5)
axs[0].set_yticks(rk['shap_interventional'], [f'{f} ({int(r)})' for f, r in rk['shap_interventional'].items()])
fig.tight_layout()
save(fig, 'fig15_rank_slopes')

# ---------- 16장: 변수 순위 Spearman, SHAP 3종 × 대체 방법 4종
t16 = pd.read_csv(OUT / 'tables' / 's16_global_spearman.csv')
ORD16 = ['knn', 'noise', 'representative', 'zero']
fig, ax = plt.subplots(figsize=(5.0, 2.6))
x = np.arange(4)
w = 0.26
for k, t in enumerate(['interventional', 'path-dependent', 'observational']):
    d = t16[t16.shap == t].set_index('method').loc[ORD16]
    v, lo, hi = d.rho.values, d.lo.values, d.hi.values
    ax.bar(x + (k - 1) * w, v, w * 0.92, color=TC[t], edgecolor='black', lw=0.5, label=TL[t],
           yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], error_kw=dict(lw=0.6, capsize=1.5))
    for xi, vi in zip(x + (k - 1) * w, v):
        ax.text(xi, 0.03, f'{vi:.2f}', rotation=90, ha='center', va='bottom', color='white', fontsize=6)
ax.set_xticks(x, [ML[m] for m in ORD16])
ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("Spearman's ρ\n(mean |SHAP| vs mean sensitivity ranks)", fontsize=7)
ax.legend(loc='upper left', ncol=3, columnspacing=0.8, handlelength=1.2, bbox_to_anchor=(0, 1.08))
save(fig, 'fig16_global_spearman')
