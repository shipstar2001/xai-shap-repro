# SHAP의 일관성과 충실성: 당뇨병 예측 모델에서 SHAP 설명가능성 검증과 민감도 비교

설명 및 신뢰 가능한 AI 팀 프로젝트 (9팀: 배성훈 · 전한결 · 백수진 · 최문준) 발표의 실험 재현 코드입니다.
UCI CDC Diabetes Health Indicators 데이터에 XGBoost를 학습하고, 발표의 세 연구 질문을 처음부터 다시 계산합니다.

| | 연구 질문 | 실험 |
|---|---|---|
| RQ1 | SHAP 계산 방식이 달라도 설명은 일관적인가? | Interventional · Tree path-dependent · Observational SHAP 비교 |
| RQ2 | SHAP 상위 변수는 실제로 예측을 더 크게 변화시키는가? | Top-K / Random-K / Bottom-K 누적 대체 × 대체 방법 4종 |
| RQ3 | SHAP 기여도와 변수 변경 민감도는 같은 의미인가? | 변수별 평균 순위 비교, Spearman 상관 |

## 1. 실행

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py --quick            # 점검용: 설명 대상 100명, 약 2분, 결과는 out_quick/
python run_all.py                    # 전체: 설명 대상 1,000명, 2코어 CPU 기준 약 13분, 결과는 out/
python run_all.py --from 4           # 4단계부터 다시 실행 (앞 단계 결과 파일이 있어야 함)
```

- 데이터는 처음 실행할 때 `ucimlrepo`로 UCI에서 내려받아 `data/cdc_diabetes_891.pkl`에 저장합니다. 인터넷이 막힌 환경이면 다른 곳에서 이 파일을 만들어 `data/`에 넣으면 됩니다.
- Jupyter에서는 `reproduce.ipynb`를 위에서부터 실행하면 됩니다.
- 단계별로 따로 실행해도 됩니다. 순서는 `run_all.py`의 `STEPS`와 같습니다.

## 2. 파일과 발표 슬라이드 대응

| 파일 | 내용 | 출력 (`out/`) | 슬라이드 |
|---|---|---|---|
| `config.py` | 설정값(`CFG`), 데이터 로드, 환자별 Spearman 함수 | – | – |
| `core.py` | 분할·모델 불러오기, SHAP 기준 표본(BG), k-NN 참조 표본(POOL), 변수 대체기 `Perturber` | – | 10 |
| `s1_train.py` | 70/15/15 층화 분할, XGBoost 학습, Test 1,000명 층화 추출 | `split.npz`, `xgb_d5.joblib`, `perf.json` | 8 |
| `s2_shap.py` | SHAP 3종, 배경 Train 100명 | `shap3.pkl` | 3, 8, 11, 12, 15, 16 |
| `s2b_shap_matched.py` | SHAP 3종, 배경을 Train 10,000명으로 맞춘 버전 | `shap3_matched.pkl` | 9 |
| `s3_sens.py` | 단일 변수 민감도 (대체 방법 4종) | `sens_random.pkl` | 14–16 |
| `s4_topk.py` | Top/Random/Bottom-K 누적 대체 (SHAP 3종 × 대체 4종) | `topk_random.pkl`, `topk_sorted.pkl` | 11, 12 |
| `s5_results.py` | 발표 수치 계산, 표 정리 | `results_summary.json`, `tables/*.csv` | 3, 8, 9, 11, 12, 15, 16 |
| `make_figures.py` | 발표 그림 | `figures/*.png`, `figures/*.pdf` | 3, 8, 9, 11, 12, 15, 16 |
| `run_all.py` | 위 단계를 순서대로 실행 | `run_log.txt` | – |
| `reference/` | 원 실험 전체 실행 결과 (비교용) | – | – |

| 그림 (`out/figures/`) | 슬라이드 |
|---|---|
| `fig03_waterfall` | 3. SHAP 분석 기법이란? (Test 환자 1명 예시) |
| `fig08_beeswarm` | 8. 데이터 및 모델 |
| `fig09_shap_types` | 9. SHAP 계산 방식에 따른 차이 |
| `fig11_topk_strategies` | 11. Top-K / Random-K / Bottom-K 누적 변경 |
| `fig12_topk_methods` | 12. 대체 방법별 Top-K 비교 |
| `fig15_rank_slopes` | 15. 변수 순위 비교: Interventional SHAP vs 민감도 |
| `fig16_global_spearman` | 16. 변수 순위 일치도 (Spearman) |

4–6장은 가상 환자(BMI 32, 고혈압, 52세)로 원리를 설명한 그림이고, 10·13·14·17·18장은 정의와 식이라 계산 코드가 없습니다.

## 3. 실험 설정

| 항목 | 설정 |
|---|---|
| 데이터 | UCI CDC Diabetes Health Indicators (id 891), 253,680명 × 21개 변수, 당뇨·전당뇨(`Diabetes_binary` = 1) 13.9% |
| 분할 | Train 70% (177,576) / Validation 15% (38,052) / Test 15% (38,052), 결과 변수로 층화, `random_state=42` |
| 모델 | XGBoost (`max_depth=5`, `learning_rate=0.1`, `tree_method='hist'`, `n_estimators=2000`, Validation logloss 조기 종료 50회 → 트리 109개) |
| 성능 (Test 전체) | AUROC 0.829, AUPRC 0.429, F1 0.468 (F1 임계값은 Validation에서 F1 최대인 값 0.244) |
| 설명 대상 | Test에서 층화 추출한 1,000명 (양성 139명) |
| SHAP 출력 척도 | 양성 예측확률 |
| Interventional SHAP | Permutation SHAP, 환자별 순열 25쌍(정순·역순). 빠진 변수는 배경 표본 값으로 바꿔 평균. 배경 = Train 무작위 100명 (기준값 15.4%) |
| Observational SHAP | k-NN 조건부 근사: 아는 변수는 고정하고, 나머지는 아는 변수만으로 표준화 거리를 잰 이웃 50명(후보 Train 10,000명)의 값으로 채움. 조합마다 이웃을 새로 찾음 |
| Tree path-dependent SHAP | `shap.TreeExplainer(feature_perturbation='tree_path_dependent')` (로그오즈) × 환자별 할선 기울기 (σ(m(x)) − σ(m₀)) / (m(x) − m₀)로 확률 척도 환산 |
| 9장의 배경 맞춤 | Interventional은 TreeSHAP 정확 계산(`model_output='probability'`)으로, 배경을 Observational 후보와 같은 Train 10,000명으로 바꿈 (기준값 13.9%). Observational은 빈 조합의 기준값만 같은 10,000명 평균으로 바꿈 |
| 예측 변화량 | \|f(x) − f(x′)\|, x′ = 일부 변수를 대체한 입력. 무작위 대체는 10회 평균 |
| 0 대체 | 대체할 변수를 0으로 |
| 대표값 대체 | Train의 중앙값(수치·순서형), 최빈값(이진형) |
| 노이즈 대체 | 수치·순서형: N(0, (0.5·SD)²)를 더한 뒤 반올림하고 Train 범위로 제한. 이진형: 30% 확률로 반전 |
| k-NN 대체 | 바꾸지 않는 변수로 표준화 유클리드 거리를 재서 참조 표본(Train 20,000명) 중 가장 가까운 10명을 찾고, 그중 1명의 값을 무작위로 사용. 여러 변수를 바꿀 때는 같은 이웃 한 명의 값을 함께 사용 |
| Top-K / Bottom-K | 환자별 \|SHAP\| 큰(작은) 순서로 K개 변수를 누적 대체, K = 0–21 |
| Random-K | 환자별 무작위 순열 10개의 평균 |
| AUSC | K = 0–5 구간 곡선 아래 넓이(사다리꼴) ÷ 5 = 구간 평균 예측 변화량 (%p) |
| Top > Random 비율 | Top-K AUSC가 Random-K AUSC보다 큰 환자 비율 |
| 민감도 | 민감도ᵢⱼ = \|f(xᵢ) − f(xᵢ에서 변수 j만 대체)\| |
| 순위 비교 (15·16장) | 1,000명의 \|SHAP\|과 민감도를 변수별로 평균한 뒤 21개 변수 순위의 Spearman 상관 |
| 방식 간 일관성 (9장) | 환자마다 21개 변수의 \|SHAP\| 순위 Spearman 상관을 구해 1,000명 평균 |
| 신뢰구간 | Top − Random 차이: 환자 단위 paired bootstrap 2,000회. 순위 Spearman: 환자 bootstrap 1,000회. 곡선 음영: 평균 ± 1.96 SE |

## 4. 재현 결과 (발표 수치와 대조)

`python run_all.py` 전체 실행 결과입니다. 새 폴더에서 처음부터 다시 실행해 `reference/`와 비트 단위로 같은 것을 확인했습니다 (`out/results_summary.json`, 원본은 `reference/results_summary.json`).

| 슬라이드 | 항목 | 코드 출력 | 발표 |
|---|---|---|---|
| 3 | 워터폴 환자 기준값 / 예측 | 15.38% / 46.15% | 15.4 / 46.1 |
| 3 | GenHlth=5, HighBP=1, HighChol=0, Education=2 | +21.23, +7.55, −5.62, +5.18 %p | +21.2, +7.5, −5.6, +5.2 |
| 8 | 트리 수, AUROC, AUPRC, F1 | 109, 0.829, 0.429, 0.468 | 같음 |
| 9 | 환자별 순위 상관 I–P / I–O / P–O | 0.97 / 0.73 / 0.73 | 같음 |
| 9 | Interventional 1–3위 평균 \|SHAP\| | GenHlth 4.77 · BMI 3.80 · HighBP 3.18 %p | 같음 (반올림) |
| 9 | 세 방식의 상위 5개 변수 집합 | 같음 | 같음 |
| 11 | AUSC Top / Random / Bottom, Top > Random | 0 대체 9.41 / 4.14 / 0.58, 86.0% | 9.4 / 4.1 / 0.6, 86% |
| | | 대표값 7.92 / 2.44 / 0.05, 97.1% | 7.9 / 2.4 / <0.1, 97% |
| | | 노이즈 3.28 / 1.74 / 0.72, 94.4% | 3.3 / 1.7 / 0.7, 94% |
| | | k-NN 8.46 / 2.40 / 0.19, 99.8% | 8.5 / 2.4 / 0.2, 99.8% |
| 12 | Top − Random [95% CI] | 0 5.28 [4.82, 5.74] · 대표값 5.47 [5.04, 5.91] · 노이즈 1.54 [1.45, 1.63] · k-NN 6.06 [5.79, 6.32] | 5.3 · 5.5 · 1.5 · 6.1 |
| 12 | 12개 조합 모두 Top > Random > Bottom | 참 | 같음 |
| 15 | Interventional SHAP vs 민감도 ρ | k-NN 0.96 · 노이즈 0.79 · 대표값 0.94 · 0 대체 0.78 | 같음 |
| 15 | CholCheck 순위 | SHAP 11위 → 0 대체 2위, 노이즈 1위 | 같음 |
| 16 | 순위 Spearman (I / P / O) | k-NN 0.96/0.97/0.83 · 노이즈 0.79/0.79/0.55 · 대표값 0.94/0.93/0.85 · 0 대체 0.78/0.76/0.64 | 같음 |

`results_summary.json`의 `supp_` 항목(환자별 순위 Spearman, 민감도 ≈ SHAP 비율)은 발표 본문에는 없고 질의응답용 참고값입니다.

## 5. 재현성 관련 사항

**난수.** 모든 난수는 seed 42에서 파생하고 단계마다 따로 둡니다. 생성 순서를 바꾸면 결과가 달라집니다.

| 용도 | 생성기 |
|---|---|
| 분할, 설명 대상 추출, XGBoost | `random_state=42` |
| BG 100명 → POOL 20,000명 (이 순서) | `default_rng(42)` |
| Permutation 순열 (환자 i) | `default_rng(1000 + i)` |
| Observational 후보 10,000명 → 거리 동점 분리 | `default_rng(49)` |
| 대체값: (사용하지 않는 주변분포 행) → 노이즈 → k-NN 이웃 순위 → 대체 행 | `default_rng(44)` |
| Random-K 순열 → \|SHAP\| 동점 분리 | `default_rng(45)` |
| k-NN 거리 동점 분리 (환자 i) | `default_rng(542 + i)` |
| Bootstrap | `default_rng(51)` |

**공통 난수.** 같은 환자·같은 반복에서는 Top/Random/Bottom-K와 SHAP 종류에 관계없이 같은 노이즈와 같은 이웃 순위를 씁니다. 비교 차이가 난수 차이에서 오지 않게 하기 위해서입니다. `core.py`의 `Perturber`는 발표에서 뺀 주변분포 대체용 난수를 쓰지 않으면서도 같은 순서로 뽑아 둡니다. 이 줄을 지우면 노이즈·k-NN 결과가 원 실험과 달라집니다.

**배경 표본 두 가지.** 9장(SHAP 계산 방식 비교)만 배경을 Train 10,000명으로 맞춘 결과(`s2b_shap_matched.py`)이고, 나머지 3·8·11·12·15·16장은 배경 Train 100명 결과(`s2_shap.py`)입니다. 그래서 3장의 기준값은 15.4%, 9장의 기준값은 13.9%입니다. 두 버전의 Interventional SHAP 환자별 순위 상관은 약 0.95입니다.

**k-NN 동점 이웃.** 이 데이터는 대부분 이진·순서형 변수라 거리가 같은 이웃이 많습니다.
- `random`(기본): 환자별 고정 난수로 동점을 나눕니다. 민감도, 11장 표, 12장 (b), 15·16장은 이 설정입니다.
- `sorted`: `argpartition` 결과 순서대로 고릅니다. 팀 원래 코드와 같은 방식이고, 11·12장의 k-NN 곡선은 이 설정입니다. K가 13 이상이면 남은 조건 변수가 적어 같은 기증자가 반복 선택되면서 평균 곡선이 튑니다 (평균 곡선이 줄어드는 K = 13, 14, 16, 17, 20).
- K = 0–5 구간(AUSC)은 두 설정이 거의 같습니다 (k-NN Top − Random 6.06%p로 동일, Top > Random 비율 99.8% vs 99.9%).

**shap TreeExplainer의 배경 표본.** shap 0.54의 `TreeExplainer(data=배열)`은 배경이 100행을 넘으면 100행만 뽑아 씁니다. 9장의 10,000명 배경은 `shap.maskers.Independent(OP, max_samples=len(OP))`로 감싸서 전부 쓰게 했습니다.

**근사가 들어간 부분.**
- Interventional SHAP(배경 100명)은 순열 25쌍 표본 추정입니다.
- Observational SHAP은 정확한 조건부 기댓값이 아니라 이웃 50명 평균으로 근사합니다 (Aas et al. 2021의 empirical 방식을 단순화).
- Path-dependent SHAP의 확률 환산(할선 기울기)은 환자 안에서 변수 간 비율을 유지하는 근사이며, 확률 척도에서의 정확한 path-dependent SHAP과 같지 않습니다.
- `model_output='probability'`인 interventional TreeSHAP은 shap 구현상 배경 행마다 로그오즈 SHAP을 확률 차이로 비례 조정한 값입니다.

**한계.** 분할·시드 1개, Test 1,000명 표본, XGBoost 한 모델, 노이즈 강도 1개입니다.

**환경.** 원 실험은 Python 3.13, Linux x86-64, `requirements.txt`의 버전으로 실행했습니다. 패키지 버전이나 OS가 다르면 결과가 소수점 아래에서 조금 달라질 수 있습니다. `--quick` 결과는 코드가 끝까지 도는지 확인하는 용도이며, 표본이 작아 수치가 발표와 다릅니다.
