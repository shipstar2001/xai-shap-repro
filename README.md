# SHAP의 일관성과 충실성: 당뇨병 예측 모델에서의 SHAP 검증

설명 및 신뢰 가능한 AI 9팀 (배성훈, 전한결, 백수진, 최문준) 프로젝트 코드입니다.

UCI CDC Diabetes Health Indicators 데이터로 XGBoost를 학습하고 다음 세 가지를 확인합니다.

- RQ1: SHAP 계산 방식(interventional, tree path-dependent, observational)이 달라도 설명이 비슷한가
- RQ2: SHAP 상위 변수를 바꾸면 예측이 더 크게 바뀌는가 (Top/Random/Bottom-K, 대체 방법 4가지)
- RQ3: SHAP 순위와 변수 하나를 바꿨을 때의 민감도 순위가 일치하는가

## 실행

```bash
pip install -r requirements.txt
python run_all.py            # 전체 (설명 대상 1,000명, 2코어 CPU에서 13분 정도)
python run_all.py --quick    # 빠른 점검 (100명, 결과는 out_quick/)
python run_all.py --from 4   # 4단계부터 다시 실행
```

데이터는 처음 실행할 때 `ucimlrepo`로 받아서 `data/`에 저장합니다. 노트북으로 보고 싶으면 `reproduce.ipynb`를 실행하면 됩니다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `config.py` | 설정값, 데이터 로드 |
| `core.py` | 데이터 분할·모델 로드, SHAP 배경 표본, 변수 대체(`Perturber`) |
| `s1_train.py` | 데이터 분할(70/15/15), XGBoost 학습, 설명 대상 1,000명 추출 |
| `s2_shap.py` | SHAP 3종 (interventional 배경 Train 100명) |
| `s2b_shap_matched.py` | SHAP 3종 (interventional 배경 Train 10,000명, RQ1용) |
| `s3_sens.py` | 단일 변수 민감도 |
| `s4_topk.py` | Top/Random/Bottom-K 누적 대체 |
| `s5_results.py` | 결과 수치와 표 정리 (`out/results_summary.json`, `out/tables/`) |
| `make_figures.py` | 그림 (`out/figures/`) |
| `run_all.py` | 위 단계를 순서대로 실행 |
| `reference/` | 저희가 돌린 전체 실행 결과 (비교용) |

## 보고서 그림·표와 코드

| 보고서 | 코드 | 출력 |
|---|---|---|
| 표 1, 표 2 | `s1_train.py` | `perf.json` |
| 그림 1 | `s2_shap.py` | `fig03_waterfall` |
| 그림 2, 그림 3 (RQ1) | `s2b_shap_matched.py` | `fig09_shap_types`, `s09_*.csv` |
| 그림 4, 그림 5, 표 3 (RQ2) | `s4_topk.py` | `fig11_topk_strategies`, `fig12_topk_methods`, `s11_s12_topk_ausc.csv` |
| 그림 6, 그림 7, 표 4 (RQ3) | `s3_sens.py` | `fig15_rank_slopes`, `fig16_global_spearman`, `s15_*.csv`, `s16_*.csv` |
| 6.3절 비율 | `s3_sens.py`, `s5_results.py` | `results_summary.json`의 `supp_pct_sensitivity_close_to_shap_R_lt_0.1` |

그림 파일 이름의 숫자는 발표 슬라이드 번호입니다.

## 실험 설정

| 항목 | 설정 |
|---|---|
| 데이터 | UCI id 891, 253,680명, 변수 21개, 양성(당뇨·전당뇨) 13.9% |
| 분할 | Train/Val/Test 70/15/15, 타깃 층화, `random_state=42` |
| 모델 | XGBoost, `max_depth=5`, `learning_rate=0.1`, `tree_method='hist'`, Val logloss 조기 종료 50 → 트리 109개 |
| 성능 (Test) | AUROC 0.829, AUPRC 0.429, F1 0.468 (임계값 0.244, Val에서 F1 최대) |
| 설명 대상 | Test에서 층화 추출한 1,000명 (양성 139명) |
| 출력 척도 | 양성 예측확률 |
| Interventional SHAP | RQ2·RQ3: Permutation SHAP, 순열 25쌍(정순·역순), 배경 Train 100명 / RQ1: TreeSHAP(`model_output='probability'`), 배경 Train 10,000명 |
| Path-dependent SHAP | `TreeExplainer(feature_perturbation='tree_path_dependent')` 로그오즈 값에 환자별 (σ(m(x)) − σ(m₀)) / (m(x) − m₀)를 곱해 확률로 환산 |
| Observational SHAP | 후보 Train 10,000명 중, 아는 변수로 잰 표준화 거리가 가까운 50명으로 나머지 변수를 채움 (조합마다 새로 찾음) |
| 대체: 0 | 해당 변수를 0으로 |
| 대체: 대표값 | Train 중앙값(수치·순서형), 최빈값(이진형) |
| 대체: 노이즈 | 수치·순서형은 N(0, (0.5·SD)²)를 더하고 반올림 후 Train 범위로 자름, 이진형은 30% 확률로 반전 |
| 대체: k-NN | 바꾸지 않는 변수로 거리를 재서 Train 20,000명 중 가까운 10명을 찾고 그중 1명의 값을 사용 |
| 반복 | 노이즈·k-NN 10회 평균, Random-K는 환자별 순열 10개 평균 |
| AUSC | K = 0–5 구간 곡선 아래 넓이(사다리꼴) ÷ 5 |
| 신뢰구간 | Top − Random: 환자 paired bootstrap 2,000회 / 순위 Spearman: 환자 bootstrap 1,000회 / 곡선 음영: 평균 ± 1.96 SE |

## 결과 확인

`python run_all.py`를 돌리면 `out/results_summary.json`이 만들어지고, `reference/results_summary.json`과 같아야 합니다. 주요 값은 다음과 같습니다.

- RQ1 환자별 순위 상관: interventional–path 0.97, interventional–observational 0.73, path–observational 0.73
- RQ2 Top − Random AUSC (interventional): 0 대체 5.28, 대표값 5.47, 노이즈 1.54, k-NN 6.06 %p
- RQ3 순위 Spearman (interventional / path / observational): k-NN 0.96/0.97/0.83, 노이즈 0.79/0.79/0.55, 대표값 0.94/0.93/0.85, 0 대체 0.78/0.76/0.64

## 참고

- RQ1만 배경 10,000명 버전(`s2b_shap_matched.py`, 기준값 13.9%)을 쓰고, 나머지는 배경 100명 버전(`s2_shap.py`, 기준값 15.4%)을 씁니다. 두 버전의 환자별 순위 상관은 0.95 정도입니다.
- shap 0.54의 `TreeExplainer`는 배경을 100행 넘게 주면 100행만 뽑아 씁니다. 10,000명을 다 쓰려고 `shap.maskers.Independent(..., max_samples=...)`로 넘겼습니다.
- 이 데이터는 이진·순서형 변수가 많아서 k-NN에서 거리가 같은 이웃이 많습니다. 기본은 동점을 무작위로 나누고(`--knn-ties random`), 그림 4·5의 k-NN 곡선만 `argpartition` 순서를 그대로 쓴 결과(`--knn-ties sorted`)입니다. `sorted`에서는 K ≥ 13에서 같은 이웃이 반복 선택돼 평균 곡선이 튑니다. K = 0–5 구간 결과는 두 방식이 거의 같습니다.
- `core.py`의 `Perturber`에는 쓰지 않는 난수를 뽑는 줄이 하나 있습니다. 예전 실험과 난수 순서를 맞추려고 남겨 둔 것이라 지우면 노이즈·k-NN 결과가 조금 달라집니다.
- 시드는 모두 42에서 시작합니다. 패키지 버전은 `requirements.txt`에 고정했고 Python 3.13, Linux에서 실행했습니다. 버전이나 OS가 다르면 소수점 아래 값이 조금 다를 수 있습니다.
- 한계: 분할·시드 1개, 모델 1개(XGBoost), 노이즈 강도 1개입니다.
