# Phase 1 보고 — Cartpole RSDR 검증 (중간, 2026-11-26)

상태: JAX 원본 seed 0–1(UDR·RSDR), 0–2(NoDR)와 mjlab 이식본 seed 0 완료. mjlab seed 1–2와 set_const consistent 비교는 큐에서 실행 중이며, 끝나면 이 문서의 표를 갱신한다.
수치 원본: `docs/reports/phase1_cartpole.json`, heatmap `phase1_cartpole.png`, 생성: `scripts/compare_cartpole.py`. 아직 학습 중인 실행은 집계하지 않는다(414 iteration 평가가 있는 실행만).

## 1. 설정
- task `Rsdr-Cartpole-Swingup-Parity`(Phase 0 §4), jax_compat 모드: iteration마다 1024 env 전체에 새 ξ, episode 중간 적용, set_const 없음, sampler score J = 960 step 평균 max(r, 0), β = −10, GMMVI update는 iteration당 1회.
- 414 iteration × 1024 env × 960 step = 407M env step (JAX와 같음).
- 평가: 64×64 cell-centred 격자(원본과 bit 단위 동일), 10 seed, 결정론적 정책. ξ마다 seed 평균을 먼저 낸 뒤 mean / CVaR10(하위 409칸) / min을 계산. mjlab 쪽은 `[seed, ξ]` 배열을 `eval/eval_<it>.npz`에 저장.
- 최악 영역: JAX UDR heatmap(seed 평균)의 하위 10% 409칸. 평균 pole 질량 배율 25.5, 평균 중력 −10.2 → 무겁고 중력이 강한 모서리.

## 2. 최종 결과 (407M step)
| | seed | mean | CVaR10 | min | 최악 영역 return | sampler의 최악 영역 질량 |
|---|---|---:|---:|---:|---:|---:|
| JAX NoDR | 0 / 1 / 2 | 212 / 128* / 119 | 39 / 26 / 23 | 12 / 2 / 15 | 31 | — |
| JAX UDR | 0 / 1 | 734 / 722 | 310 / 359 | 217 / 229 | 338 | (0.10) |
| JAX RSDR | 0 / 1 | 762 / 755 | 585 / 592 | 383 / 369 | 608 | 0.244 |
| mjlab NoDR | 0 | 172 | 16 | 6 | 84 | — |
| mjlab UDR | 0 | 711 | 277 | 48 | 310 | (0.10) |
| mjlab RSDR | 0 | 734 | 507 | 303 | 559 | 0.301 |

\* JAX seed 1 NoDR는 학습 중 value loss가 4.5e17까지 발산하고 brax `assert_is_replicated`로 종료됨(원본 동작으로 기록). 평가 파일은 끝까지 저장되어 집계에 포함.

RSDR − UDR (같은 seed):
| | Δmean | ΔCVaR10 | Δmin |
|---|---:|---:|---:|
| JAX (seed 0, 1) | +30 ± 4 | +254 ± 29 | +153 ± 19 |
| mjlab (seed 0) | +23 | +229 | +255 |

## 3. 성공 기준 (mjlab seed 0, 잠정)
| 기준 | JAX | mjlab |
|---|---|---|
| RSDR CVaR10 > UDR | 성립 (2/2 seed) | 성립 (277 → 507) |
| RSDR min > UDR | 성립 (2/2) | 성립 (48 → 303) |
| 최악 영역 return 개선 | 338 → 608 | 310 → 559 |
| sampler가 최악 영역에 집중 | 0.244 (uniform 0.10) | 0.301 |
| mean 손실 없음 | +30 | +23 |

## 4. JAX ↔ mjlab 일치도 (잠정, mjlab 1 seed)
- 같은 방법끼리 heatmap Pearson 상관: UDR 0.79, RSDR 0.70 (NoDR 0.33; NoDR는 공칭 ξ 하나로만 학습해 격자 대부분이 학습 분포 밖이라 일치 대상이 아님).
- mjlab이 mean에서 UDR −17, RSDR −24 낮음(JAX seed 2개 평균 대비). RSDR CVaR10은 81 낮음.
- mjlab UDR의 min(48)이 낮은 것은 무거운 pole·강한 중력 모서리에서 실패하기 때문(heatmap 오른쪽 아래 어두운 영역). JAX UDR도 같은 영역이 가장 약하지만 ~220 수준을 유지.
- 원인 후보(Phase 0 §4의 남는 차이): RSL-RL Gaussian + action clip vs 원본 tanh-Gaussian, 상태 독립 std, GAE 계산 시점. 3 seed 결과에서 차이가 JAX seed 편차를 넘으면 RSL-RL 설정만으로 가능한 분포 ablation(상태 의존 std / Beta)을 제안할 예정.
- 허용 오차 제안(3 seed 후 확정): mjlab 3-seed 평균이 JAX 3-seed 평균 대비 mean ±5%, CVaR10·min은 JAX seed 범위 ± 2σ_seed 이내. 그리고 RSDR − UDR의 부호와 크기(CVaR10·min 개선)가 재현될 것. 현재 seed 0은 RSDR mean(−3.2%)은 범위 안, RSDR CVaR10은 JAX 2 seed 범위(585–592) 밖.

## 5. 학습 곡선 (seed 평균, 46 iteration = 45.2M step 간격)
| 45M step 단위 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JAX UDR CVaR10 | 484 | 511 | 542 | 382 | 454 | 364 | 389 | 273 | 334 |
| mjlab UDR CVaR10 | 224 | 338 | 456 | 269 | 332 | 401 | 279 | 215 | 277 |
| JAX RSDR CVaR10 | 501 | 546 | 531 | 569 | 550 | 474 | 573 | 552 | 588 |
| mjlab RSDR CVaR10 | 407 | 488 | 534 | 380 | 399 | 485 | 494 | 465 | 507 |
| JAX UDR mean | 724 | 738 | 752 | 713 | 738 | 700 | 730 | 657 | 728 |
| mjlab UDR mean | 673 | 717 | 733 | 704 | 730 | 746 | 708 | 682 | 711 |
| JAX RSDR mean | 696 | 735 | 739 | 751 | 742 | 716 | 754 | 745 | 758 |
| mjlab RSDR mean | 609 | 696 | 745 | 707 | 699 | 704 | 735 | 750 | 734 |

- 두 구현 모두 UDR의 CVaR10이 크게 흔들리고 학습 후반에 떨어지는 경향이 있음. RSDR은 두 구현 모두 더 높고 안정적임.
- mjlab은 초기(45M step)가 JAX보다 느림(UDR mean 673 vs 724). 후반 mean은 비슷함.
- 학습 전 정책(mjlab): mean 47.5, CVaR10 5.5.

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
| mjlab | 3,244 s | 3,220 s | 3,219 s |
| 배율 | 2.8× | 2.8× | 2.4× |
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

## 7. 알려진 사소한 문제
- RSDR·평가 통계가 RSL-RL logger의 loss dict로 전달되어 tensorboard 태그가 `Loss/gmm/*`, `Loss/eval/*`, `Loss/rsdr/*`로 기록됨(콘솔에도 "Mean ... loss"). 값은 정확함. 큐가 끝난 뒤 RSL-RL을 바꾸지 않는 방식(runner의 writer에 직접 기록)으로 정리 예정. 실행 중에 코드를 바꾸면 seed 간 조건이 달라지므로 보류.

## 8. 남은 일
- mjlab seed 1–2 → 3 seed 기준으로 §2–§5 갱신, 허용 오차 판정.
- set_const consistent 비교(UDR/RSDR × 3 seed, `runs/mjlab_consistent`) → jax_compat 결과와 비교.
- 일치도가 허용 오차 밖이면 분포 ablation 제안(설정만 변경).
