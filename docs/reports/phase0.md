# Phase 0 보고 — 버전 고정, Cartpole 정렬, 물리 비교 (2026-11-26)

## 1. 환경 (실측)
| 항목 | 값 |
|---|---|
| GPU / 드라이버 | RTX 3090 24GB (GPU 0), T400 2GB (GPU 1), 드라이버 570.211.01 (CUDA ≤ 12.8) |
| mjlab 쪽 (`uv.lock`) | Python 3.12.3, mjlab 1.6.0 @ `d872bfd`, mujoco 4.0.1, mujoco-warp 4.0.1, warp-lang 1.17.0, torch 2.14.1+cu126, rsl-rl-lib 5.5.2, tensordict 0.15.6 |
| JAX 기준 쪽 (`rsdr-env`, 변경 없음) | Python 3.11.15, jax 0.9.2, mujoco/mjx 3.6.0, brax 0.14.2, warp-lang 1.12.0; 원본 코드 worktree 75e2555 (Cartpole 코드 = 544f9ff) |

- PyPI의 torch ≥ 2.14, warp-lang ≥ 1.18은 CUDA 13 빌드라 이 드라이버에서 GPU를 못 씀 → cu126 torch, warp 1.17.0으로 고정.
- PyPI `mjlab` 1.6.1은 `d872bfd`와 다른 계열(mujoco-warp 3.11, rsl-rl 5.4.2) → git 커밋으로 설치. MJWarp HEAD는 이 mjlab과 비호환.
- JAX 쪽: 셸의 `LD_LIBRARY_PATH`(`/usr/local/cuda-12.8`, ROS, cuda-11.3이 앞에 옴)가 JAX가 쓰는 pip CUDA 라이브러리를 가려 cuSPARSE 로드 실패 → 실행 스크립트에서 `unset LD_LIBRARY_PATH`. 원본 코드는 GPU가 하나만 보여야 하므로 `CUDA_VISIBLE_DEVICES=0`.
- 이 프로젝트 실행 시 ROS의 `PYTHONPATH`를 비움(`env -u PYTHONPATH`); 안 하면 pytest가 ROS 플러그인을 불러 실패.

## 2. 사실 재확인 (프롬프트 3절)
| 항목 | 결과 |
|---|---|
| per-world DR, `@requires_model_fields`, 초기화 때 1회 확장 + graph 재생성 | 맞음 |
| `opt.gravity`는 확장 안 됨 | 맞음. 추가로 `sim.model.clear_cache()` 필요(안 하면 torch 쓰기가 옛 배열로 감). `rsdr_mjwarp/attach/model_fields.py` |
| SetConstGroup 매핑 | 맞음. 추가: 필드를 손으로만 확장하면 파생 필드가 확장 안 되어 set_const 결과가 world 0에만 들어감 → startup term으로 파생 필드까지 확장 |
| reset 이벤트 뒤 set_const가 모든 world에 실행 | 맞음 |
| reset 순서 | sim.reset → scene.reset → reset 이벤트(+set_const) → obs history 초기화 …, 관측은 step 끝 forward 1회 뒤 |
| "Swingup은 모든 env가 같이 reset" | mjlab `train`은 `init_at_random_ep_len=True` → 엇갈림. RsdrRunner가 이 값을 직접 정함(parity는 False) |
| "contact off라 set_const 무관" | **일부 틀림**. slider 관절 한계 제약의 연화가 `dof_invweight0`(질량 의존)에 달림. 측정: 무거운 pole이 한계를 밀 때 300 step 뒤 cart 위치 최대 8.4e-2 차이(§5) |
| `per_substep` + `max` | step별 substep 평균의 최대값임(순간 최대 아님) → Phase 3에서 별도 구현 |
| pd_gains는 position XmlActuator만 | 맞음 |
| MJWarp `set_const` vs MuJoCo C | 회전 자유도가 없는 body(cart)의 `body_invweight0` 회전 성분: C는 0, MJWarp는 병진 값 복사. contact/equality가 없으면 사용되지 않음(Cartpole 무영향). FR3 contact에서 재확인 필요 |
| 1-iteration solver 경고 | MJWarp가 수렴 못 한 world마다 매 step `printf`(1024 world면 step당 최대 1024줄) → parity task에서 출력 비트만 끔(overflow 플래그 기록은 유지, 물리 무변경) |

## 3. reward 정규화 확인 (요청 사항)
`tests/gpu/test_reward_normalization.py` (통과):
- mjlab env reward = Σ wᵢ·rᵢ × (step_dt if `scale_rewards_by_dt` else 1). native Cartpole(step_dt 0.05)은 원시 reward × 0.05, parity(×dt 끔)는 원시 reward.
- 원시 reward = 원본 dm_control 공식(upright·centered·small_control·small_velocity), 상대오차 1e-5 이내.
- sampler score J = mean(max(r_env / factor, 0)) → 원본과 같은 [0, 1] 스케일. r_env를 그대로 쓰면 native에서 β가 1/20로 줄어드는 효과(β=−10 → −0.5).
- mjlab `Episode_Reward/*` 로그 = 한 episode의 step당 원시 reward 평균.
- 차이: small_control에 mjlab은 clip되지 않은 policy action을 씀(원본은 tanh 출력이라 |a| ≤ 1). |a| ≥ 1이면 small_control = 0.8.

## 4. Cartpole 정렬
- `Rsdr-Cartpole-Swingup`: mjlab Swingup cfg 그대로 + RSDR term(startup 필드 확장, pending-ξ reset term, critic 동역학 관측). ξ는 episode 단위, set_const consistent.
- `Rsdr-Cartpole-Swingup-Parity`: cfg 값만 변경 — decimation 1 / 10 s(1000 step), euler, iterations 1, ls_iterations 4, contact·eulerdamp off, reward ×dt 끔, actor 11차원(qvel 4-step history), critic 16차원(+ pole 질량, inertia 3, gravity z 원시값), reset noise 표준편차 0.01(uniform), 1024 env. PPO: actor 4×32 / critic 5×256 swish, lr 1e-3 고정, γ 0.995, λ 0.95, clip 0.3, entropy 0.01, value 0.25(clip 없음), grad clip 사실상 없음, minibatch별 advantage 정규화, obs 정규화, 960 step × 16 epoch × 32 minibatch, 414 iteration, PPO reward ×10.
- 남는 차이(RSL-RL을 바꾸지 않으므로): Gaussian+clip(원본 tanh-Gaussian), 상태 독립 std, GAE를 iteration당 1회(원본은 minibatch마다 30-step 구간), 초기화, mjlab history는 reset 때 0이 아니라 첫 값으로 채움, mjlab reset은 매번 새 초기 상태(원본은 첫 reset 상태 재사용).
- 원본 mjlab task와 RSL-RL이 바뀌지 않았음을 테스트로 확인(`test_original_task_and_rsl_rl_untouched`).

## 5. 물리 비교 (JAX 원본 vs mjlab, `docs/reports/physics_parity.json`)
10개 시나리오(ξ 5개 × swing-up/한계 충돌), 300 step. 원본 fixture는 원본의 `domain_randomize_eval`/`mjx_env`로 생성.
| 비교 | mjlab vs MJX-warp | 원본 내부(MJX-warp vs MJX-jax) |
|---|---|---|
| 한 스텝, 한계 미접촉 | ≤ 1.9e-6 (qvel) | ≤ 3.5e-7 |
| 한 스텝, slider 한계 | ≤ 7.5e-2 | ≤ 9.1e-2 |
| open-loop 300 step | 9/10 시나리오에서 원본 내부 차이 이하, 1개 동급(2.65e-2 vs 2.63e-2) | 최대 2.6e-2 |
| set_const on/off (mjlab) | 한계 미접촉 ~1e-7, 무거운 pole 한계 접촉 최대 8.4e-2 | — |

- solver 반복 1회라 한계 제약 응답이 초기 추정(warm start)에 좌우됨: 원본 MJX-warp에서도 새 data(warm start 0) 한 스텝과 이어지는 궤적의 다음 상태가 한계에서 최대 9.6e-2 다름.
- 제안 허용 오차(테스트로 고정, `tests/gpu/test_physics_parity.py`): 한계 미접촉 한 스텝 1e-5, 한계 한 스텝 ≤ 1.5 × max(원본 backend 편차, 1e-3), open-loop ≤ 2 × max(원본 backend 편차, 1e-4).

## 6. 처리량 (random action, steady-state, `docs/reports/bench_rollout_*.json`)
| world | parity env-steps/s (경고 출력 끈 뒤) | parity (끄기 전) | native env-steps/s (physics), 끄기 전 |
|---:|---:|---:|---:|
| 1 | 361 | 292 | 238 (1,190) |
| 256 | 89,107 | 67,174 | 56,897 (284,486) |
| 1024 | 358,063 | 249,104 | 227,470 (1,137,352) |
| 4096 | 1,379,666 | 817,301 | 834,007 (4,170,034) |
- 1000 step 측정, 실행 전체 wall-clock은 3.3–3.9 s(생성 0.1–0.7 s, warm-up 0.3 s 포함). step당 약 2.8 ms로 world 수와 거의 무관(Python/launch 지배).
- ξ 전체 쓰기 0.17 ms, + set_const(ALL) 4.2 ms (경고 출력 끈 뒤).
- native 열은 경고를 끄기 전 측정(native task는 solver 반복이 충분해 경고가 거의 없음).
- 학습 중 처리량은 Phase 1 보고서(`phase1_cartpole.md`) 참고.

## 7. Phase 1 A (GMMVI) 중간 결과
- 단위 테스트 18개 + JAX parity: 같은 배치로 한 스텝 최대 상대오차 6.4e-6, 30 step replay 2.8e-5, η·KL bound·ridge 동일, 성공/실패 분기 차이 0.
- toy 수렴(256² 격자 TV, `docs/reports/gmmvi_toy.json`): cartpole_like β=−10 JAX 0.010 / 이식본 0.016±0.011, 그 외 동급. 원본 특성: ring3 β=−10 + mixture 샘플링에서 원본·이식본 모두 실패(TV 0.996 / 0.71) — 샘플을 못 받는 성분이 tanh 포화 경계로 밀려남.
- 원본 특성 재현: 느슨한 KL bound에서 첫 bisection이 η=e⁵에서 멈춤(절대 폭 0.1 조건), 실패 시 ridge가 오히려 1e-6으로 줄어듦(옵션으로 수정 가능).

## 8. mjlab RSDR sanity run (46 iteration, seed 0, GPU을 JAX 기준선과 공유)
| 같은 예산 (46 iteration = 45.2M step) | mean | CVaR10 | min |
|---|---:|---:|---:|
| mjlab RSDR (β=−10) | 608.5 | 407.5 | 239.3 |
| JAX RSDR (gmmppo β=−10), 첫 epoch 평가 | 710.2 | 505.0 | 329.6 |
| JAX UDR (ppo), 첫 epoch 평가 | 734.9 | 490.9 | 318.0 |
- 파이프라인(ξ 스케줄, GMMVI 업데이트, 평가, checkpoint) 정상. 학습 전 정책: mean 47.5.
- 같은 예산에서 이식본이 약 100점 낮음(seed 1개). 후보 원인: PPO 구현 차이(원본 tanh-Gaussian·상태 의존 std, minibatch마다 GAE 재계산). 3 seed 본 실험 후 판단하고, 필요하면 RSL-RL 설정만으로 가능한 `HeteroscedasticGaussianDistribution`(상태 의존 std) / `BetaDistribution`(유계 action) ablation.
- 원본 JAX에서 UDR·RSDR 모두 학습이 진행될수록 CVaR10/min이 떨어짐(seed 0: UDR CVaR10 491 → 310). 최종값과 함께 학습 곡선을 보고할 것.
- GPU 공유 상태라 시간 값(iteration 23–70 s, 평가 242–344 s)은 기록용이 아님.
