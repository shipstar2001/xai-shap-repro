"""전체 파이프라인 실행.
  python run_all.py            # 전체 (설명 대상 1,000명)
  python run_all.py --quick    # 점검용 (100명, 결과는 out_quick/)
  python run_all.py --from 4   # 4단계부터 다시 실행 (앞 단계 결과 파일이 있어야 함)"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    (1, 'train (8장)', ['s1_train.py']),
    (2, 'SHAP 3종, 배경 100명 (3·8·11·12·15·16장)', ['s2_shap.py']),
    (2, 'SHAP 3종, 배경 10,000명으로 맞춤 (9장)', ['s2b_shap_matched.py']),
    (3, '단일 변수 민감도 (15·16장)', ['s3_sens.py']),
    (4, 'Top/Random/Bottom-K, k-NN 동점 무작위 (11·12장 표)', ['s4_topk.py']),
    (4, 'Top/Random/Bottom-K, k-NN 동점 정렬 순서 (11·12장 k-NN 곡선)', ['s4_topk.py', '--knn-ties', 'sorted', '--methods', 'knn']),
    (5, '수치 정리', ['s5_results.py']),
    (6, '피규어', ['make_figures.py']),
]

ap = argparse.ArgumentParser()
ap.add_argument('--quick', action='store_true')
ap.add_argument('--from', dest='start', type=int, default=1)
a = ap.parse_args()
env = dict(os.environ, XAI_QUICK='1' if a.quick else '0', PYTHONUNBUFFERED='1')
out = ROOT / ('out_quick' if a.quick else 'out')
out.mkdir(exist_ok=True)
log = open(out / 'run_log.txt', 'a', encoding='utf-8')
t_all = time.time()
for no, name, cmd in STEPS:
    if no < a.start:
        continue
    print(f'\n===== [{no}] {name} =====', flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env)
    msg = f'[{no}] {name}: {time.time()-t:.0f}s (exit {r.returncode})'
    print(msg, flush=True)
    log.write(msg + '\n')
    log.flush()
    if r.returncode != 0:
        sys.exit(f'중단: {" ".join(cmd)} 실패')
print(f'\n완료: {(time.time()-t_all)/60:.1f}분, 결과 폴더 {out}')
