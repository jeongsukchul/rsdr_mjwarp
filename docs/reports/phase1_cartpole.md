# Phase 1 보고 — Cartpole RSDR 검증 (jax_compat 3 seed, 2026-11-27)

상태: JAX 원본과 mjlab 이식본 모두 NoDR / UDR / RSDR × seed 0–2 완료(407M step). mjlab set_const consistent 모드 UDR/RSDR × 3 seed도 완료(§9).
수치 원본: `docs/reports/phase1_cartpole.json`, heatmap `phase1_cartpole.png`, 생성: `scripts/compare_cartpole.py`. 414 iteration 평가가 있는 실행만 집계한다.

## 1. 설정
- task `Rsdr-Cartpole-Swingup-Parity`(Phase 0 §4), jax_compat 모드: iteration마다 1024 env 전체에 새 ξ, episode 중간 적용, set_const 없음, sampler score J = 960 step 평균 max(r, 0), β = −10, GMMVI update는 iteration당 1회.
- 414 iteration × 1024 env × 960 step = 407M env step (JAX와 같음).
- 평가: 64×64 cell-centred 격자(원본과 bit 단위 동일), 10 seed, 결정론적 정책. ξ마다 seed 평균을 먼저 낸 뒤 mean / CVaR10(하위 409칸) / min을 계산. mjlab 쪽은 `[seed, ξ]` 배열을 `eval/eval_<it>.npz`에 저장.
- 학습 seed 집계: 학습 seed마다 위 통계를 낸 뒤 학습 seed에 대해 평균 ± 표준편차(n=3). heatmap 그림 제목의 수치는 학습 seed 평균 heatmap에서 계산한 값이라 표와 조금 다르다.
- 최악 영역: JAX UDR heatmap(학습 seed 평균)의 하위 10% 409칸. 평균 pole 질량 배율 25.4, 평균 중력 −10.2 → 무겁고 중력이 강한 모서리.

## 2. 최종 결과 (407M step)
학습 seed별 (mean / CVaR10 / min):
| | seed 0 | seed 1 | seed 2 | 평균 ± 표준편차 (mean / CVaR10 / min) |
|---|---|---|---|---|
| JAX NoDR | 212 / 39 / 12 | 128* / 26 / 2 | 119 / 23 / 15 | 153 ± 52 / 30 ± 9 / 10 ± 7 |
| JAX UDR | 734 / 310 / 217 | 722 / 359 / 229 | 717 / 410 / 249 | 724 ± 9 / 360 ± 50 / 232 ± 16 |
| JAX RSDR | 762 / 585 / 383 | 755 / 592 / 369 | 688 / 447 / 263 | 735 ± 41 / 541 ± 82 / 338 ± 66 |
| mjlab NoDR | 172 / 16 / 6 | 240 / 34 / 21 | 208 / 152 / 98 | 207 ± 34 / 67 ± 74 / 41 ± 49 |
| mjlab UDR | 711 / 277 / 48 | 766 / 528 / 265 | 759 / 364 / 139 | 745 ± 30 / 390 ± 127 / 151 ± 109 |
| mjlab RSDR | 734 / 507 / 303 | 782 / 483 / 175 | 765 / 483 / 226 | 761 ± 24 / 491 ± 14 / 235 ± 65 |

\* JAX seed 1 NoDR는 학습 중 value loss가 4.5e17까지 발산하고 brax `assert_is_replicated`로 종료됨(원본 동작으로 기록). 평가 파일은 끝까지 저장되어 집계에 포함.

최악 영역(409칸) return과 sampler 질량(GMM 샘플 중 최악 영역에 들어간 비율, uniform이면 0.10):
| | 최악 영역 return, seed 0 / 1 / 2 | 학습 seed 평균 heatmap 기준 | sampler 질량, seed 0 / 1 / 2 |
|---|---|---:|---|
| JAX UDR | 316 / 364 / 421 | 367 | (0.10) |
| JAX RSDR | 603 / 614 / 490 | 569 | 0.249 / 0.241 / 0.256 |
| mjlab UDR | 309 / 561 / 397 | 422 | (0.10) |
| mjlab RSDR | 557 / 503 / 511 | 524 | 0.301 / 0.521 / 0.330 |

RSDR − UDR (같은 seed 번호끼리, 평균 ± 표준편차):
| | Δmean | ΔCVaR10 | Δmin | seed 0 / 1 / 2의 ΔCVaR10 |
|---|---:|---:|---:|---|
| JAX | +11 ± 34 | +181 ± 127 | +107 ± 81 | +275 / +233 / +37 |
| mjlab | +15 ± 8 | +101 ± 138 | +84 ± 172 | +229 / −45 / +119 |
- 같은 seed 번호라도 두 방법의 학습은 서로 다른 난수 경로라 짝지은 차이의 분산이 큼. 방법별 평균끼리 비교하면 mjlab CVaR10 390 → 491, min 151 → 235.
- mjlab seed 1의 ΔCVaR10이 음수인 것은 그 seed의 UDR이 특히 잘 된 경우(CVaR10 528, 9개 UDR 실행 중 최고)이고, RSDR 자체는 세 seed 모두 483–507로 고름.

## 3. 성공 기준 (3 seed)
| 기준 | JAX | mjlab |
|---|---|---|
| RSDR CVaR10 > UDR (방법별 평균) | 360 → 541 | 390 → 491 |
| 같은 seed 번호에서 성립 | 3/3 | 2/3 (seed 1 예외, 위 설명) |
| RSDR min > UDR (방법별 평균) | 232 → 338 | 151 → 235 |
| 같은 seed 번호에서 성립 | 3/3 | 2/3 (seed 1: 265 → 175) |
| 최악 영역 return 개선 | 367 → 569 | 422 → 524 |
| sampler가 최악 영역에 집중 (uniform 0.10) | 0.249 ± 0.007 | 0.384 ± 0.120 |
| mean 손실 없음 | +11 | +15 |
| 학습 seed 간 편차 감소 (CVaR10 표준편차) | 50 → 82 (감소 안 함) | 127 → 14 |

판정: RSDR의 효과(CVaR10·min·최악 영역 개선, mean 손실 없음, sampler가 어려운 영역에 집중)는 mjlab에서 재현됨. 개선 폭은 JAX보다 작고(ΔCVaR10 +101 vs +181), 그 차이는 대부분 mjlab UDR 쪽의 큰 seed 편차에서 옴.

## 4. JAX ↔ mjlab 일치도
- 같은 방법끼리 학습 seed 평균 heatmap의 Pearson 상관: UDR 0.87, RSDR 0.79 (1 seed일 때 0.79 / 0.70). NoDR 0.51은 공칭 ξ 하나로만 학습해 격자 대부분이 학습 분포 밖이라 일치 대상이 아님. 칸별 평균 절대 차이: UDR 52, RSDR 51.
- heatmap 모양은 같음: 두 구현 모두 오른쪽 아래(무거운 pole·강한 중력)가 가장 어둡고, 왼쪽 위 띠 모양 구조도 일치. mjlab UDR은 그 모서리의 경계가 더 뚜렷하고 어두움(min이 낮은 이유).
- 허용 오차(Phase 1 중간 보고에서 제안한 것) 판정:
  | 항목 | 기준 | UDR | RSDR |
  |---|---|---|---|
  | mean | JAX 평균 ±5% | +2.9% 통과 | +3.5% 통과 |
  | CVaR10 | 각 seed가 JAX seed 범위 ± 2σ_seed | [210, 510]; 277 / 528 / 364 → seed 1이 위쪽으로 벗어남 | [283, 755]; 3개 모두 통과 |
  | min | 같음 | [185, 281]; 48 / 265 / 139 → seed 0, 2가 아래로 벗어남 | [132, 514]; 3개 모두 통과 |
  | RSDR − UDR 부호 | CVaR10·min 개선 | 방법별 평균 기준 통과 | |
- 벗어나는 것은 UDR의 min(그리고 그에 따른 seed 편차)뿐. JAX UDR의 min 표준편차가 16으로 작아 범위가 좁은 탓도 있지만, mjlab UDR 3개 중 2개가 JAX 3개 모두보다 낮으므로 실제 차이로 봄. RSDR은 모든 항목이 범위 안.
- 원인 후보(Phase 0 §4의 남는 차이): RSL-RL Gaussian + action clip vs 원본 tanh-Gaussian, 상태 독립 std, GAE 계산 시점. UDR에서 어려운 모서리의 학습이 덜 되는 것은 정책 분포 차이와 관련 있을 수 있음. RSL-RL 설정만으로 가능한 ablation(상태 의존 std 등)으로 확인할 수 있음 — §8.

## 5. 학습 곡선 (학습 seed 3개 평균, 46 iteration = 45.2M step 간격)
| 45M step 단위 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JAX UDR mean | 717 | 736 | 747 | 722 | 739 | 708 | 733 | 666 | 724 |
| mjlab UDR mean | 658 | 725 | 746 | 703 | 728 | 720 | 740 | 728 | 745 |
| JAX RSDR mean | 700 | 735 | 742 | 701 | 717 | 719 | 751 | 746 | 735 |
| mjlab RSDR mean | 611 | 590 | 697 | 701 | 698 | 725 | 751 | 756 | 761 |
| JAX UDR CVaR10 | 471 | 503 | 528 | 426 | 471 | 395 | 420 | 290 | 360 |
| mjlab UDR CVaR10 | 321 | 421 | 484 | 257 | 300 | 342 | 381 | 376 | 390 |
| JAX RSDR CVaR10 | 511 | 546 | 543 | 479 | 509 | 489 | 570 | 555 | 541 |
| mjlab RSDR CVaR10 | 384 | 330 | 489 | 482 | 451 | 519 | 509 | 478 | 491 |
| JAX UDR min | 312 | 307 | 331 | 264 | 280 | 259 | 265 | 202 | 232 |
| mjlab UDR min | 211 | 229 | 233 | 108 | 118 | 164 | 156 | 156 | 151 |
| JAX RSDR min | 345 | 368 | 346 | 340 | 338 | 300 | 374 | 398 | 338 |
| mjlab RSDR min | 222 | 203 | 245 | 302 | 212 | 317 | 264 | 219 | 235 |

- 두 구현 모두 UDR의 CVaR10·min이 중반 이후 떨어지는 경향이 있고, RSDR은 끝까지 유지됨.
- mjlab은 초반이 느림(45–90M step에서 RSDR mean 611 / 590 vs JAX 700 / 735). 후반 mean은 mjlab이 오히려 조금 높음.
- mjlab UDR min은 135M step 이후 233 → 108로 떨어진 뒤 회복하지 못함. JAX UDR도 331 → 202로 떨어지지만 더 높게 유지.
- 학습 전 정책(mjlab): mean 46, CVaR10 5.4.

GMMVI 진단(mjlab RSDR seed 0, iteration 1 / 46 / 92 / 184 / 276 / 414):
| | | | | | | |
|---|---:|---:|---:|---:|---:|---:|
| KL(q‖uniform) | 2.55 | 0.14 | 0.12 | 0.87 | 0.50 | 0.28 |
| 성분 update 성공 비율 | 1.00 | 0.95 | 0.90 | 0.95 | 1.00 | 1.00 |
| 평균 KL bound | 0.90 | 0.117 | 0.105 | 0.095 | 0.074 | 0.056 |
| score J 평균 | 0.015 | 0.51 | 0.58 | 0.48 | 0.59 | 0.64 |
| 샘플 pole 질량 배율 평균 | 14.6 | 17.3 | 17.4 | 14.5 | 19.5 | 18.8 |
- 첫 iteration의 KL 2.55는 학습 전 J가 거의 0이라 target이 평평할 때 초기 GMM(prior 0.1)이 좁기 때문. 이후 uniform에 가깝게 퍼졌다가, 정책이 좋아지면서 무거운 pole 쪽으로 질량이 이동.
- jax_compat 모드라 set_const 호출 0회(의도대로).

## 6. 시간 (실측, RTX 3090 단독)
실행 1회 wall-clock (414 iteration = 407M step, 평가 10회 포함):
| | NoDR | UDR | RSDR |
|---|---:|---:|---:|
| JAX 원본 (seed 1–2) | 1,148 s | 1,155–1,156 s | 1,330–1,336 s |
| mjlab (seed 0–2) | 3,230–3,347 s | 3,211–3,241 s | 3,219–3,239 s |
| 배율 | 2.8–2.9× | 2.8× | 2.4× |
- JAX seed 0은 일부 시간 다른 실행과 GPU를 공유해 제외(1,203 / 1,297 / 1,517 s).
- JAX RSDR이 UDR보다 ~175 s 긴 것은 평가 때 sampler heatmap 그리기 등 학습 밖 작업 때문(학습 시간 자체는 동일). mjlab은 세 방법이 같음.

iteration 1회(983,040 env step) 분해. JAX는 원본의 `profile_training_cost=true`(92 iteration, `profile_training_jax.json`), mjlab은 `scripts/profile_training.py`(`profile_training_mjlab.json`)와 학습 로그 중앙값:
| | JAX | mjlab | 배율 |
|---|---:|---:|---:|
| 수집(rollout, 960 step) | 0.36 s | 3.98 s | 11× |
| PPO update(16 epoch × 32 minibatch = 512 step) | 2.09 s | 3.05 s | 1.5× |
| sampler update + 새 ξ | (update 안, 차이 없음) | 0.01 s | — |
| iteration 합 | 2.45 s | 7.05 s | 2.9× |
| 평가 1회(64×64 × 10 seed) | 약 7–11 s | 30.6 s | 약 3–4× |
| 시작(생성·compile·초기 평가) | 30 s (RSDR 54 s) | 약 10 s + 초기 평가 30 s | — |

mjlab 수집 1 step(1024 env) 분해(각 부분 뒤 동기화):
| 부분 | ms/step |
|---|---:|
| mjlab `env.step` 전체 | 2.70 |
|  └ 그중 물리(`sim.step`, CUDA graph) | 0.23 |
|  └ 그중 RSDR wrapper 추가분 | 0.05 |
| 정책 `alg.act` | 0.72 |
| RSL-RL `check_nan` | 0.24 |
| RSL-RL storage `process_env_step` | 0.18 |
| 합 | 약 3.9 |
- env step당 CUDA kernel 392개, GPU가 실제로 일하는 시간은 1.0 ms/step → 약 75%가 Python/kernel launch 대기. 동기화 유무와 관계없이 같은 시간이 걸림(CPU 쪽 launch가 병목).
- 물리 자체는 JAX 수집 전체(0.37 ms/step, 정책 포함)와 비슷한 수준. 차이는 mjlab manager(관측·reward·종료·reset·history)와 RSL-RL 단계별 torch 연산이 kernel 수백 개로 나뉘어 Python에서 하나씩 launch되는 데서 생김. JAX는 rollout 960 step 전체가 XLA `scan` 하나로 compile됨.
- 같은 이유로 world 수를 늘려도 step 시간이 거의 같음(random action 벤치 1024 → 4096 world: 2.9 → 3.0 ms/step).
- PPO update도 eager torch라 minibatch step당 6.0 ms(JAX 4.1 ms).
- GMMVI update 단독(1024 샘플, 20 성분, β=−10, cartpole 형태 toy target, 414 update, `scripts/bench_gmmvi.py`·`tools/jax_reference/bench_gmmvi_jax.py`; GPU는 진행 중인 학습과 공유):
  | | update 1회 중앙값 | 414회 합 |
  |---|---:|---:|
  | JAX 원본, GPU(jit) | 4.9 ms | 2.0 s |
  | 이식본, CPU(학습 설정) | 8.0 ms | 3.3 s |
  | 이식본, GPU | 14.8 ms (p90 45 ms) | 6.1 s |
  | JAX 원본, CPU | 214 ms | 89 s |
  → 실행 1회(약 3,200 s)의 0.1% 수준이라 학습 시간 차이와 무관. 이식본은 작은 행렬(2차원, 20 성분)이라 GPU보다 CPU가 빠름.
- PPO update 차이(1.5×)는 대부분 계산량 자체(critic 5×256, minibatch 30,720, 512 step). 같은 크기 MLP로 512 step만 재면 3.75 s(FP32) / 3.40 s(TF32), GPU 공유 상태 → TF32로 10% 정도만 줄어 주원인이 아님.
- 동시에 학습 3개를 돌려도 총 처리량이 같았음(20.7 s/iteration). CUDA context 간 time-slicing 때문으로 보임.

### 6.1 속도 개선 (실측, GPU 단독, 2026-11-27)
mjlab과 RSL-RL 코드는 바꾸지 않고 설정과 RSDR 쪽 코드만 바꿈. 학습 수치(PPO·sampler 입력)는 그대로.

| 항목 | 전 | 후 | 근거 |
|---|---:|---:|---|
| RSL-RL step마다 NaN 검사 끄기(`check_for_nan=False`), 대신 RsdrVecEnv가 iteration마다 1번 검사 | 수집 3.92 s/iteration | 3.67 s/iteration (−6%) | `profile_training_mjlab_nancheck{1,0}.json`, 동기화하지 않은 iteration 2회 평균 |
| 평가 일괄 실행(`eval_seed_batch=10`, 40,960 world) | 31.1 s/회 | 4.96 s/회 (6.3×) | `bench_eval.json` |
| 학습 2개 동시 실행 + MPS | 6.90 s/iteration (1개) | 2개가 각각 9.10 s/iteration → 처리량 1.52× | `bench_concurrency.txt` |

- NaN 검사: RSL-RL 검사 0.19 ms/step이 0.007 ms로 줄고, 대신 RsdrVecEnv의 GPU 쪽 누적 검사가 step당 kernel 21개(392 → 413)와 약 0.12 ms를 더함. 순 효과 0.25 s/iteration. PPO update(3.2–3.3 s)는 그대로.
- 평가 일괄 실행: world 수를 10배 늘려도 step 시간이 거의 같아서(launch가 병목) 시간이 seed 수에 거의 비례해 줄어듦. 1 / 2 / 5 / 10 → 31.1 / 15.9 / 7.5 / 4.96 s. GPU 메모리 1.1 → 2.3 GB. 실행 1회(평가 10회)에서 약 260 s 절약. 정책 평균 return은 일괄 크기와 관계없이 47.45–47.47(reset noise 난수만 다름).
- 동시 실행 (25 iteration, 평가 없음, 실행당 iteration 시간 중앙값; 처리량 = 1개 기준 대비):
  | 동시 실행 수 | MPS 없음 | 처리량 | MPS | 처리량 |
  |---|---:|---:|---:|---:|
  | 1 | 6.90 s | 1.00× | 6.97 s | 0.99× |
  | 2 | 13.55 s | 1.02× | 9.10 s | 1.52× |
  | 3 | 19.80 s | 1.05× | 12.9–16.2 s | 1.3–1.6× (실행마다 다름) |
  | 4 | 26.1 s | 1.06× | 20.4 s | 1.35× |
  - MPS 없이는 CUDA context끼리 시간을 나눠 써서 동시 실행 이득이 없음. MPS로는 2개일 때 가장 좋음. 3개 이상에서 나빠지는 이유는 재지 않았음(추정: 수집은 launch 대기라 겹치기 좋지만, 계산이 많은 PPO update끼리는 서로 겹치지 않음).
  - 권장: `scripts/mps.sh start; MPS=1 PARALLEL=2 scripts/run_mjlab_cartpole.sh`.
- 전체 효과 실측: §6.2.

### 6.2 전체 효과 실측 (모든 옵션 켬, UDR·RSDR seed 0을 MPS로 2개 동시)
`scripts/mps.sh start; SEEDS=0 METHODS="udr rsdr" LOG_ROOT=runs/mjlab_fast MPS=1 PARALLEL=2 scripts/run_mjlab_cartpole.sh` (로그 `runs/mjlab_fast.log`).

| | 이전 (1개씩 차례로) | 이후 (2개 동시, MPS) |
|---|---:|---:|
| 실행 2개 전체 wall-clock | 6,439 s (3,220 + 3,219) | 3,750 s (1.72×) |
| 실행 1개 wall-clock | 3,219–3,220 s | 3,714–3,730 s |
| iteration 시간 중앙값 | 7.05 s | 8.78–8.83 s |
| 평가 1회 | 30.6 s | 4.9–6.9 s (다른 실행과 GPU 공유) |
| 학습 sps (실행 2개 합) | 140k | 약 222k (JAX 391k) |

결과 (mean / CVaR10 / min, 414 iteration):
| | 이전 seed 0 | 이번 seed 0 | 이전 3 seed 범위 |
|---|---|---|---|
| UDR | 711 / 277 / 48 | 709 / 274 / 136 | 711–766 / 277–528 / 48–265 |
| RSDR | 734 / 507 / 303 | 767 / 547 / 213 | 734–782 / 483–507 / 175–303 |
- 같은 seed라도 GPU 비결정성과 평가 reset noise 난수(일괄 실행)가 달라 수치가 똑같지는 않음. 모두 기존 seed 편차 안이거나 그 근처(RSDR CVaR10 547은 compat 범위보다 조금 높고, JAX 범위 447–592 안).
- tensorboard 태그: `rsdr/*`, `gmm/*`, `eval/*`로 기록되고 `Loss/*`에는 PPO 손실만 남음(확인).
- 3 seed × 3 방법(9개) 실행 시간 추정: 2개씩 동시 실행하면 약 3,750 s × 4.5 ≈ 4.7시간(이전 9 × 3,230 s ≈ 8.1시간). 실행 2개 묶음의 실측값으로 계산한 것이며 9개 전체는 재지 않았음.

## 7. 알려진 사소한 문제
- RSDR·평가 통계가 RSL-RL logger의 loss dict로 전달되어 tensorboard 태그가 `Loss/gmm/*`, `Loss/eval/*`, `Loss/rsdr/*`로 기록됨(콘솔에도 "Mean ... loss"). 값은 정확함. RSL-RL을 바꾸지 않고 `rsdr/*`, `gmm/*`, `eval/*` 태그로 기록하도록 고침(`perf` 합침, eb07653). 이후 실행부터 적용.

## 8. 남은 일
- (완료) set_const consistent 비교 → §9.
- (완료) 속도 개선 측정·합치기 → §6.1. 전체 효과 실측(2개 동시 + MPS, 처리량 1.72×) → §6.2.
- 선택: UDR min 차이 확인용 분포 ablation(설정만 변경, 예: 상태 의존 std). RSDR 효과 재현에는 필요 없으므로 Phase 2와 병행 가능.

## 9. set_const consistent vs jax_compat (mjlab, 3 seed)
설정은 §1과 같고 `--agent.rsdr.set-const-mode consistent`만 다름: ξ를 쓸 때마다 `set_const`로 질량 의존 파생 상수(`body_invweight0`, `dof_invweight0` 등)를 다시 계산. 평가도 같은 모드로 함(평가 env가 학습 cfg의 set_const_mode를 씀). set_const 호출은 실행당 415회(초기 1 + iteration당 1). Cartpole은 contact가 없어 차이는 slider 관절 한계 제약의 연화에서만 생김(Phase 0 §5: 무거운 pole이 한계를 밀 때 300 step 뒤 cart 위치 최대 8.4e-2).
수치 원본: `docs/reports/phase1_cartpole_consistent.json/.png`(`scripts/compare_cartpole.py --mjlab-root runs/mjlab_consistent --out docs/reports/phase1_cartpole_consistent`).

| | seed 0 | seed 1 | seed 2 | 평균 ± 표준편차 (mean / CVaR10 / min) | 최악 영역 | sampler 질량 |
|---|---|---|---|---|---:|---:|
| compat UDR | 711 / 277 / 48 | 766 / 528 / 265 | 759 / 364 / 139 | 745 ± 30 / 390 ± 127 / 151 ± 109 | 422 | — |
| consistent UDR | 769 / 540 / 241 | 733 / 462 / 194 | 743 / 188 / 123 | 748 ± 18 / 397 ± 185 / 186 ± 60 | 441 | — |
| compat RSDR | 734 / 507 / 303 | 782 / 483 / 175 | 765 / 483 / 226 | 761 ± 24 / 491 ± 14 / 235 ± 65 | 524 | 0.38 |
| consistent RSDR | 752 / 476 / 198 | 789 / 590 / 385 | 781 / 597 / 419 | 774 ± 20 / 554 ± 68 / 334 ± 119 | 576 | 0.31 |
| (참고) JAX RSDR | 762 / 585 / 383 | 755 / 592 / 369 | 688 / 447 / 263 | 735 ± 41 / 541 ± 82 / 338 ± 66 | 569 | 0.25 |

| | ΔCVaR10 (RSDR − UDR, 방법별 평균) | Δmin | 같은 seed 번호에서 CVaR10 개선 | JAX heatmap과 Pearson (UDR / RSDR) |
|---|---:|---:|---|---|
| JAX | +181 | +107 | 3/3 | — |
| mjlab compat | +101 | +84 | 2/3 | 0.87 / 0.79 |
| mjlab consistent | +158 | +148 | 2/3 (seed 0: 540 → 476) | 0.90 / 0.80 |

- 두 모드의 결과는 학습 seed 편차 안에서 같은 그림: heatmap 상관(compat ↔ consistent) UDR 0.90, RSDR 0.89. RSDR > UDR(방법별 평균)도 두 모드에서 성립.
- consistent RSDR이 수치상 가장 좋음(CVaR10 554, min 334, JAX RSDR과 거의 같음). 그러나 seed 3개의 표준편차(CVaR10 68, min 119)를 고려하면 모드 차이를 결론 내릴 수 없음.
- 두 모드 모두 UDR은 seed마다 크게 다름(CVaR10 188–540). RSDR의 이득 크기가 seed 짝짓기에 민감한 것도 이 UDR 편차 때문.
- 시간: 실행 1회 3,196–3,250 s(compat와 같음). set_const 4.2 ms × 415회 ≈ 2 s.
- 결론: Cartpole에서는 set_const 여부가 학습 결과를 바꾸지 않음. FR3(contact 있음)에서는 파생 상수가 contact 응답에 직접 들어가므로 Phase 2는 consistent를 기본으로 하고, jax_compat는 비교용으로만 둠.

## 10. 정책 분포 ablation (mjlab, jax_compat, 2026-11-27)
UDR min이 JAX 범위보다 낮은 이유를 보려고 actor 분포만 바꿈(`Rsdr-Cartpole-Swingup-Parity-{HetStd,Beta}`, 나머지 설정은 §1과 같음). HetStd = 상태 의존 std Gaussian(init std 0.694, std 범위 0.001–10), Beta = Beta 분포, action 범위 [−1, 1]. 수치 원본: `docs/reports/phase1_ablation_{HetStd,Beta}.json/.png`.

| | seed 0 | seed 1 | seed 2 | 평균 (mean / CVaR10 / min) | 최악 영역 | sampler 질량 |
|---|---|---|---|---|---:|---:|
| JAX UDR | 734 / 310 / 217 | 722 / 359 / 229 | 717 / 410 / 249 | 724 / 360 / 232 | 367 | — |
| JAX RSDR | 762 / 585 / 383 | 755 / 592 / 369 | 688 / 447 / 263 | 735 / 541 / 338 | 569 | 0.25 |
| mjlab Gaussian UDR (§2) | 711 / 277 / 48 | 766 / 528 / 265 | 759 / 364 / 139 | 745 / 390 / 151 | 422 | — |
| mjlab HetStd UDR | 740 / 327 / 150 | 487 / 157 / 109 | 739 / 418 / 186 | 655 / 301 / 148 | 319 | — |
| **mjlab Beta UDR** | 776 / 591 / 297 | 751 / 558 / 270 | 771 / 576 / 259 | **766 / 575 / 275** | **586** | — |
| mjlab Beta RSDR | 696 / 494 / 255 | 768 / 606 / 410 | (취소) | 732 / 550 / 333 | 586 | 0.28 |

- HetStd: 불안정. seed 1은 마지막 직전 평가까지 CVaR10 606–632였다가 마지막 평가에서 157로 떨어짐. seed 0의 CVaR10도 평가마다 130–540을 오감.
- Beta UDR: 세 seed 모두 CVaR10 558–591, 최악 영역 586으로 JAX RSDR(541, 569)과 같은 수준. 학습 후반 평가 5회의 CVaR10이 모두 450–590 사이로 안정적.
- Beta RSDR(seed 2개, 세 번째는 FR3에 GPU를 주려고 취소): Beta UDR보다 CVaR10·최악 영역이 나아지지 않음(550 vs 575, 586 vs 586). min은 높고(333 vs 275) mean은 낮음(732 vs 766).
- 해석: Gaussian 정책에서 보인 UDR의 약한 최악 성능(CVaR10 360–397)은 상당 부분 정책 분포(무한 범위 Gaussian + 행동 clip)의 문제였고, 행동 범위가 있는 Beta 정책은 UDR만으로 최악 영역을 잘 풂. 이 설정의 Cartpole에서는 RSDR의 이득이 Gaussian 정책일 때만 나타남. RSDR 효과를 주장할 때 정책 분포를 함께 밝혀야 함. seed 수(2–3)가 적어 차이의 크기는 확정적이지 않음.
