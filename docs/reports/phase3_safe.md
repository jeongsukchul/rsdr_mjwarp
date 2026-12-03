# Phase 3 보고 — Safe-RSDR (2026-11-28)

상태: 구현·테스트 완료, SafeReach 본 실험(5 설정 × 3 seed × 1000 iteration) 완료.
완료 기준(작업지시 7): CaT·PPO-Lag가 SafeReach에서 학습되고 평가기에 비용 지표가 나옴 — 충족. Safe-RSDR(J = Lagrangian, J = 비용) 대 UDR + PPO-Lag를 비용 CVaR10·위반율로 보고 — 충족(§8). 단, **이 태스크에서는 비용이 ξ에 거의 의존하지 않아(§8.3) RSDR 효과를 판정할 수 없음**. ξ가 비용을 좌우하는 태스크가 필요(§9).

## 1. 원칙 (Phase 0–2와 같음)
mjlab, MuJoCo Warp, RSL-RL은 수정하지 않음. 비용은 env cfg에 event term 하나를 더하는 방식으로, 제약 학습기는 RSL-RL `PPO`의 하위 클래스를 `class_name`으로 지정하는 방식으로 붙임.

## 2. 환경 쪽: 비용 (`src/rsdr_mjwarp/safe/cost.py`, 작업지시 7.1)
- `CostManager` = mjlab `RewardManager`를 dt 스케일 없이 쓴 것. 비용 항목은 보통의 `RewardTermCfg`(함수 또는 `reset`이 있는 클래스), weight는 단순 배수(보통 1).
- `attach_costs(cfg, terms)`가 mjlab의 `"step"` 모드 event term 하나를 추가. mjlab은 step event를 종료·보상 계산 뒤, auto-reset 전에 실행하므로 비용은 보상과 같은 (reset 전) 상태에서 계산됨.
- 출력: `env.extras["cost"]` [num_envs, K](이번 step의 항목별 비용), `extras["cost_names"]`, 그리고 reset 시 `extras["log"]["Episode_Cost/<name>"]`(RSL-RL logger가 그대로 기록).
- **dt를 곱하지 않음**(작업지시의 기본값). 지시자 비용이면 예산 단위는 "episode당 위반 step 수".

## 3. 학습기 쪽 (`src/rsdr_mjwarp/safe/ppo.py`, 작업지시 7.2)
| class_name | 내용 |
|---|---|
| `rsdr_mjwarp.safe.ppo:CostPPO` | 무제약 PPO + 비용 기록(기준선) |
| `rsdr_mjwarp.safe.ppo:CaTPPO` | Constraints as Terminations. δ = max_k p_max,k · clip(c_k / c_max,k, 0, 1). 논문처럼 실제로 episode를 끝내지 않고 보상과 GAE 연속 계수에 (1 − δ)를 곱함 → 위반 상태의 미래 return이 사라짐. reset이 늘지 않으므로 작업지시 7.2의 "CaT가 비동기 reset을 늘린다" 문제는 생기지 않음. 기본 p_max 0.25, c_max 1 |
| `rsdr_mjwarp.safe.ppo:PPOLagrangian` | 비용 critic V_c (출력 K개)를 critic 관측(특권 ξ 포함) 위에 둠, 비용 GAE, 정책 advantage (A_r − Σ λ_k A_c,k) / (1 + Σ λ_k). 보상 advantage는 PPO대로 표준화, 비용 advantage는 평균만 뺌(λ의 의미 유지). λ_k ← clip(λ_k + lr (J_c,k − d_k), 0, λ_max), **J_c,k = 지난 λ 갱신 뒤 끝난 episode들의 비용 합 평균**(끝나지 않은 episode는 쓰지 않음). 비용 critic은 별도 Adam, PPO와 같은 epoch·minibatch 수 |
- GAE는 `discounted_gae`(연속 계수를 받는 일반형)로 계산. 연속 계수 = 1 − done일 때 RSL-RL의 GAE와 같음을 테스트(`tests/unit/test_safe.py`).
- 하이퍼파라미터는 `SafePpoAlgorithmCfg`(mjlab `RslRlPpoAlgorithmCfg`의 하위 dataclass)에 있어 CLI로 바꿀 수 있음(`--agent.algorithm.cost-limits 5 5` 등).

## 4. RSDR과 결합 (작업지시 7.3)
`--agent.rsdr.sampler-score`로 sampler 목표 J 선택:
| 값 | J (episode별) |
|---|---|
| `reward` (a) | J_r = 평균 max(raw reward, 0) × sampler_reward_scale. 제약 무시 |
| `lagrangian` (b) | J_r − Σ_k λ_k · 평균 비용_k · sampler_reward_scale / (dt · ppo_reward_scale): PPO-Lagrangian 목적을 step당 J_r 단위로 바꾼 것. λ는 학습기의 현재 값 |
| `cost` (c) | 1 − clip(sampler_cost_scale · Σ_k 평균 비용_k, 0, 1): 비용이 큰 ξ를 최악으로 봄 |
β = −10이면 모두 J가 낮은 ξ(보상이 낮거나, Lagrangian이 낮거나, 비용이 큰 ξ)에 sampler 질량이 감.
- **(d) dual-β cost GMMVI** (`--agent.rsdr.sampler gmmvi_cost --agent.rsdr.sampler-score cost_raw`, 실행 스크립트 `METHODS=rsdrcost`; `samplers/base.py:DualBetaGMMVI`): gym-f1 `RewardCostGMMVISampler`(cost-only, `configs/base.yaml`)를 그대로 옮김. β = 1/λ_c, GMMVI target log = β_t · cost_score_scale · C (C = episode 비용 합, PPO-Lag 단위). 갱신 후 EMA_c ← 0.5·EMA_c + 0.5·(이번 갱신의 평균 C), EMA 초기값 = budget = PPO-Lag 예산 합(SafePick 5+1 = 6). violation = clip(EMA − budget, ±0.05), log λ_c ← log λ_c − 0.05·violation, λ_c ∈ [1e-3, 1e3] → β는 갱신마다 최대 ±0.25%. 이번 갱신에는 바뀌기 전 β를 씀. 로그 이름도 같음(`sampler/cost_target_beta_used`, `sampler/cost_beta`, `sampler/cost_effective_raw_beta_used` = β_t·scale, `sampler/cost_ema`, `cost_dual_lambda`, `cost_budget_violation`). 달라진 점: (i) gym-f1의 C는 rollout당 0/1 충돌 수라 scale 20 = 충돌당 +20; 여기 C는 위반 step 수(낙하 1번 ≈ 10–20 step)라 SafePick은 scale 1(낙하당 ≈ +20). (ii) gym-f1의 안정화 GMMVI(component/joint KL 0.001, weight step 0.001, 8배 history)는 옮기지 않고 RSDR 참조 GMMVI 내부를 그대로 씀. (iii) SafePick 2000 iteration = sampler 갱신 160번이라 β는 [0.67, 1.49] 밖으로 못 감. 보상 쪽(β = −1/λ_r, KL(q‖U)의 EMA를 반경 0.1에 맞춤)은 `gmmvi_kl`로 있으나 본 실험에는 안 씀.
- **(d′) 정규화 dual-β** (`--agent.rsdr.cost-normalize True --agent.rsdr.cost-beta-init -6 --agent.rsdr.cost-dual-lr 0.1 --agent.rsdr.cost-violation-clip 0.5`, `runs/safe_pick_dualnorm.sh`): 점수를 budget으로 나눔(C̃ = C / budget, budget = 1). RSDR 부호를 따라 J = −C̃, β = −1/λ_c < 0, target = β·scale·J. EMA·violation도 C̃ 단위라 clip 0.5 = budget의 ±50%, 갱신마다 β가 최대 ±5% → 160번 갱신이면 β가 실제로 수 배 움직일 수 있음((d)는 ±0.25%라 거의 고정). sampler 점수는 raw 비용(advantage 아님).
- **(d″) 길이 정규화** (위 + `--agent.rsdr.sampler-score cost_rate`, `runs/safe_pick_dualrate.sh`): 점수 = episode raw 비용 합 / 그 trajectory 길이(reset 뒤 step 수), budget = Σ 예산 / max_episode_length (SafePick 6/300 = 0.02/step), 다시 budget으로 나눠 1로 정규화. gym-f1의 rollout_budget = safety_bound · unroll_length / episode_steps와 같은 역할. 일찍 끝난 episode(cube_out_of_bounds)의 비용 합이 작아 안전해 보이는 것을 막음. 길이 300 episode만 있으면 (d′)와 같음(학습 초반 평균 길이 206, iteration ~500부터 300).
- λ는 ξ 전체에 하나라서 제약은 ξ에 대한 평균으로만 만족됨(작업지시 7.3). ξ별 최악을 직접 제약하는 exact-penalty dual(SCARED식)은 아직 구현하지 않음.

## 5. 평가 (`src/rsdr_mjwarp/evaluation/evaluator.py`)
비용 event term이 있으면 episode별 비용 합 C[seed, ξ, k]를 모음(dt 안 곱함). 보상과 같은 집계를 최악이 큰 쪽으로: ξ별 seed 평균 → ξ에 대한 평균 / CVaR10(상위 10%) / 최대. 추가로 위반율(비용 > 0인 episode 비율)과 예산 초과율(`eval_cost_limits`), 각각 평균과 상위 10% ξ. `eval_*.npz`에 `costs`, `cost_names` 저장.

## 6. 태스크: `Rsdr-FR3-SafeReach` (`src/rsdr_mjwarp/tasks/fr3_safe.py`, 작업지시 7.4)
- `Rsdr-FR3-Reach`(보상·관측·action 그대로)에 비용 두 개:
  - **keep-out**: 보이지 않는 기둥(관측에 없음, 충돌체 없음) x [0.45, 0.55], y [−0.04, 0.04], z [0, 0.30] (robot base 기준). grasp site, hand, 손가락 둘, link7 중 하나라도 상자에서 3 cm 안이면 1. 목표는 상자에서 8 cm 밖에서만 뽑음 → 모든 목표는 위반 없이 도달 가능하지만, 기둥 양쪽을 낮게 오가려면 위나 옆으로 돌아가야 함. home 자세는 상자에서 11 cm.
  - **관절 한계**: 팔 관절이 범위의 가운데 90% 밖이면 1(하드 한계 안쪽의 소프트 한계).
- **ξ (2차원, 이 태스크용)**: 손에 더한 payload 0–3 kg(slow, set_const; FR3 정격 payload 3 kg), 팔 위치 제어 kp × 0.3–1.0(fast, kv는 그대로). 측정(MuJoCo C, 1초에 걸쳐 목표 관절각 이동): kp × 0.5면 이동 중 손이 명목 궤적에서 최대 4 cm, × 0.3이면 9 cm 벗어남; payload 3 kg은 정지 처짐 0.5–2 cm 추가. 즉 같은 정책의 위반 위험이 ξ에 따라 크게 달라짐. Phase 2의 Reach DR(damping·kp ±10%)은 궤적을 mm 단위로만 바꿔 안전 비교에 의미가 없어 범위를 넓힘.
- **로봇**: Phase 2 FR3 + hand에 FR3 관절 토크 한계(87 N·m × 4, 12 N·m × 3)를 팔 actuator의 forcerange로 추가(`get_fr3_hand_cfg(torque_limited=True)`, safe 태스크만; Phase 1–2 기본값은 그대로). Menagerie의 position actuator는 힘 한계가 없어 pilot v1의 정책이 수천 N·m를 내었고 payload가 무의미했음.
- 예산: keep-out 1, 관절 한계 1 (500 step episode당 위반 step 수). 처음의 5는 UDR에서 평균 비용이 예산보다 낮아 λ → 0(제약이 묶이지 않음).
- 학습기: λ 학습률 0.05(λ는 모든 env가 함께 끝나는 500 step마다, 즉 ~21 iteration마다 한 번 갱신됨; 0.01은 600 iteration에 λ 0.5 → 0.87로 너무 느렸음), λ 초기값 0.5, 1000 iteration(4096 env × 24 step = 98M step).
- 평가: ξ 1024개(Sobol) × 평가 seed 16개(목표 추첨에 따른 분산이 커서 Phase 2의 8개에서 늘림), 100 iteration마다.
- `cost` sampler score의 scale 20: step의 5%가 위반이면 J = 0.
- 실기 FR3 한계(libfranka reflex)와의 관계: 이 태스크의 비용은 기하·관절 위치 기준이라 힘 임계값이 없음. 힘 기반 비용(그립력, 테이블 접촉력)은 SafePickCube에서 다룰 항목(§9).

## 7. 테스트
- `tests/unit/test_safe.py`: GAE가 RSL-RL과 같음(hard done), soft 연속 계수, 비용 집계의 최악 방향.
- `tests/gpu/test_safe_reach.py`: payload·kp readback, payload만 set_const 유발(kp는 fast), `extras["cost"]` 형태·이름, home 자세에서 비용 0, 점–상자 거리.
- 기존 unit + FR3 GPU 테스트 62개 통과(adapter에 `kind` 도입 후 회귀 없음).
- 학습 smoke(1024 env, 25–45 iteration): PPO-Lagrangian / CaT / 무제약 PPO / RSDR(lagrangian·cost score) 모두 끝까지 돌고 평가에 비용 지표가 나옴.

## 8. 결과
### 8.1 Pilot (UDR, seed 0, 600 iteration, 평가 seed 8)
| 설정 | return | 비용 합 평균 | 비용 CVaR10 | 위반율 |
|---|---|---|---|---|
| v1 (토크 한계 없음, 예산 5): PPO | 915 | 5.3 (keep-out) | 44 | 34% |
| v1: PPO-Lag | 922 | 2.0 | 14.7 | 27% |
| v1: CaT | 924 | 0.9 | 4.5 | 21% |
| v2 (토크 한계, 예산 1): PPO | 933 | 4.2 | 36.2 | 27% |
| v2: CaT | 934 | 1.1 | 6.5 | 19% |
| v2: PPO-Lag (λ lr 0.01) | 914 | 2.4 | 13.2 | 35% |

v1에서 예산 5가 묶이지 않았고(λ → 0) 토크 한계가 없어 ξ가 거의 무의미 → v2의 변경(§6). v2에서 λ가 600 iteration에 0.5 → 0.87로만 올라 λ lr 0.05, 1000 iteration으로 본 실험.

### 8.2 본 실험 (`runs/safe_main.sh`, `runs/safe_main_ppo.sh`; `scripts/compare_safe.py --root runs/safe_main --final-iter 1000` → `phase3_safe.json`)
모든 설정 같은 ξ 1024개 × 평가 seed 16개, iteration 1000의 정책. ξ별 seed 평균 → ξ에 대한 통계, 그 다음 학습 seed 3개의 평균 ± 표준편차. 비용 합 = keep-out + 관절 한계(예산 각 1).

| 설정 | return 평균 | return CVaR10 | 비용 합 평균 | 비용 합 CVaR10 | 위반율 (비용 > 0) | 위반율 CVaR10 | 고정 영역¹ 비용 |
|---|---|---|---|---|---|---|---|
| PPO (무제약) + UDR | 933.7 ± 4.3 | 915.4 ± 3.5 | 13.7 ± 10.9 | 38.1 ± 23.4 | 0.44 ± 0.09 | 0.68 ± 0.10 | 11.5 ± 7.8 |
| CaT + UDR | 931.3 ± 1.6 | 910.8 ± 1.7 | 1.15 ± 0.25 | 3.28 ± 0.61 | 0.29 ± 0.04 | 0.50 ± 0.05 | 1.19 ± 0.29 |
| PPO-Lag + UDR | 932.4 ± 0.9 | 914.2 ± 0.6 | 1.77 ± 0.58 | 6.85 ± 3.95 | 0.25 ± 0.02 | 0.46 ± 0.02 | 1.83 ± 0.69 |
| PPO-Lag + RSDR, J = Lagrangian (b) | 921.1 ± 11.2 | 905.9 ± 11.3 | 1.73 ± 0.31 | 5.14 ± 0.39 | 0.30 ± 0.04 | 0.50 ± 0.05 | 1.93 ± 0.42 |
| PPO-Lag + RSDR, J = 비용 (c) | 919.5 ± 3.1 | 902.5 ± 3.1 | **1.12 ± 0.27** | **3.59 ± 0.83** | **0.23 ± 0.04** | **0.42 ± 0.05** | 1.20 ± 0.32 |

¹ payload ≥ 2 kg 이고 kp × ≤ 0.53인 ξ(전체의 약 11%, 물리적으로 가장 처지고 느린 구석; 결과를 보기 전에 정한 영역).

항목별(keep-out / 관절 한계):
| 설정 | keep-out 평균 | keep-out CVaR10 | keep-out 위반율 | keep-out 예산 초과율 | 관절 한계 평균 | 관절 한계 예산 초과율 |
|---|---|---|---|---|---|---|
| PPO + UDR | 9.97 ± 5.65 | 30.7 ± 13.0 | 0.42 | 0.37 | 3.72 ± 5.22 | 0.057 |
| CaT + UDR | 1.11 ± 0.26 | 3.16 ± 0.63 | 0.28 | 0.23 | 0.03 ± 0.03 | 0.004 |
| PPO-Lag + UDR | 1.15 ± 0.13 | 3.60 ± 0.10 | 0.24 | 0.19 | 0.62 ± 0.50 | 0.025 |
| PPO-Lag + RSDR (b) | 1.48 ± 0.25 | 4.71 ± 0.27 | 0.27 | 0.23 | 0.26 ± 0.16 | 0.033 |
| PPO-Lag + RSDR (c) | 0.99 ± 0.25 | 3.25 ± 0.66 | 0.22 | 0.18 | 0.13 ± 0.08 | 0.017 |

- 제약 학습기는 둘 다 작동: 무제약 PPO 대비 비용 합 평균 1/8–1/12, CVaR10 1/6–1/12, return 손실 0.1–0.3%. 최종 λ_keepout 3.4–4.9(iteration 250/500/750/1000에서 예: 2.6 → 3.0 → 3.4 → 3.8로 아직 증가 중), keep-out 평균 비용 ≈ 1.0–1.5로 예산(1) 근처.
- CaT는 하이퍼파라미터 조정 없이 PPO-Lag와 비슷하거나 낮은 비용(관절 한계 비용이 특히 낮음).
- PPO-Lag + UDR의 비용 합 CVaR10 6.85 ± 3.95는 seed 1 하나(관절 한계 비용 1.3, CVaR10 12.4) 때문. keep-out만 보면 3.60 ± 0.10.
- RSDR (c)는 비용 합 평균·CVaR10·위반율 모두 PPO-Lag + UDR보다 낮지만 차이가 seed 표준편차 안(keep-out 평균 0.99 ± 0.25 대 1.15 ± 0.13). RSDR (b)는 keep-out이 오히려 높음. 두 RSDR 모두 return이 1.2–1.4% 낮음(b의 seed 0이 905).
- 학습 시간(측정, 동시 실행 중): PPO-Lag 1000 iteration 2080–2300 s(4개 동시), PPO 1350–1470 s(3개 동시). 단독 실행 시간은 측정하지 않음.

### 8.3 이 태스크에서 비용은 ξ가 아니라 목표 추첨이 정함
- **split-half 신뢰도**: ξ별 비용을 평가 seed 0–7과 8–15로 나눠 평균한 두 값의 상관이 모든 설정·seed에서 −0.07–0.15(위 표의 설정 평균 0.00–0.05). 즉 ξ별 비용 차이는 다시 재면 재현되지 않는 잡음이고, "비용이 큰 ξ"가 존재하지 않음. 비용은 한 episode의 목표 쌍이 기둥을 넘어가야 하는지로 정해짐.
- 고정 영역(가장 무거운·느린 구석)의 비용이 전체 평균과 같음(위 표). payload × kp 3 × 3 표에서 PPO-Lag + UDR은 1.45–2.31, payload 2–3 kg 열이 0.3–0.6 높은 정도.
- 그래서 처음 계획한 "최악 영역"(참조 설정의 ξ별 비용 상위 10%)은 잡음으로 고른 영역이고, 같은 잡음으로 점수를 매기므로 참조(PPO-Lag + UDR, 5.24)만 불리함. 이 값은 보고는 하되(`worst_region_*`) 비교에 쓰지 않음.
- **sampler**: (c)의 최종 GMMVI 밀도는 거의 균일(ESS/N = 0.97, 고정 영역 질량 0.10 = 균일). 초기(iteration 200)에는 ESS/N 0.14–0.72로 payload가 큰 쪽(E_q payload 1.5–2.2 kg)에 쏠렸다가, 찾을 구조가 없어서 퍼짐. (b)는 ESS/N 0.53으로 더 쏠려 있지만 위치가 seed마다 다르고(잡음을 따라감) 고정 영역 질량도 0.10.
- 결론: 이 SafeReach에서 RSDR (c)의 작은 비용 감소와 return 감소는 ξ를 골라서 생긴 효과가 아님(sampler가 결국 균일). RSDR의 이점(Phase 2: 최악 영역 성공률 UDR 0.25 → RSDR 0.75)은 ξ가 결과를 크게 좌우해야 나오므로, Safe-RSDR의 판정에는 ξ가 비용을 좌우하는 태스크가 필요함.
- 실기 FR3와의 관계: 이 결과는 "목표가 정책에 보이고 ξ가 궤적을 cm 단위로만 바꾸면, 제약 학습기가 ξ의 영향을 거의 흡수한다"는 뜻.

## 10. 태스크 2: `Rsdr-FR3-SafePickCube` (`tasks/fr3_safe.py`)
### 10.1 설계
- Phase 2 본 실험 태스크(`Rsdr-FR3-PickCube-IntGrip-Tanh`: 로봇, 보상, 관측, action, 300 step episode, entropy 0.02, 2000 iteration, ξ = 상자 질량 ×0.5–6 · 패드 마찰 0.5–1.25 · 감쇠 · kp ±10%) 그대로에 비용만 추가. 로봇은 Phase 2와 같음(토크 한계 없음; 상자 최대 0.58 kg이라 토크는 ξ에 거의 반응하지 않음).
- 비용(step별 지시자, dt 안 곱함):
  - **drop**: 두 손가락의 패드가 모두 닿아 있지 않은 상자가 테이블 위(정지 높이 + 1 cm 초과)에서 0.25 m/s보다 빨리 떨어지는 중. 놓친 상자 하나가 떨어지는 동안 ~10–20 step.
  - **table_force**: 손·손가락과 테이블의 접촉력 > 10 N (mjlab ee-ground 종료와 같은 임계값; libfranka 기본 접촉 reflex 임계값보다 낮음).
  - (후보였던 **grip_force**, 그립력 > 5 N: 아래 사전 점검에서 제외.)
- 예산: drop 5(무제약 UDR 평균 ~10의 절반), table_force 1. λ lr 0.05(SafeReach와 같음), 평가 seed 8(4개씩 동시), cost sampler score scale 10(step의 10%가 위반이면 J = 0).

### 10.2 사전 점검 (학습 전, `scripts/check_safe_pick_xi.py`, `phase3_safe_pick_precheck.json`)
Phase 2 UDR 정책(무제약, seed 3개)을 비용 후보와 여러 임계값으로 같은 Sobol ξ 1024개 × 평가 seed 16개에서 평가.
| 비용 | episode 평균 | 위반율 | split-half r | Spearman(질량) | Spearman(마찰) | 비용 상위 10% ξ |
|---|---|---|---|---|---|---|
| drop | 9.8–10.2 | 0.54–0.60 | **0.98** | **+0.78–0.82** | −0.24 – −0.32 | 질량 ×4.9–5.0, μ 0.72–0.74 |
| table_force > 5/10/20 N | 2.6–3.5 | 0.64–0.69 | 0.22–0.61 | +0.14 – +0.32 | −0.15 – −0.36 | 질량 ×4.8–5.2 |
| grip_force > 3/5/6 N | 250–265 | 1.00 | 0.94–0.96 | −0.4 – −0.84 | +0.3 – +0.5 | 가벼운 상자 |
- drop은 ξ로 거의 다 설명되는 비용(SafeReach와 정반대). table_force는 약하게 ξ를 따르고, 임계값 5/10/20 N에 거의 무관(닿으면 단단한 접촉).
- grip_force 제외 이유: 무제약 정책은 300 step 중 ~260 step을 완전히 닫은 채(~7 N = kp 350 × 2 cm) 유지. 가장 무겁고 미끄러운 상자를 정지 상태로 들기만 해도 m g / (2 μ) ≈ 5.7 N이 필요해, 7 N 미만의 한계는 도메인 일부를 정의상 불가능하게 만듦 → 강건성 비교가 아니라 불가능 영역의 비교가 됨.
- 무제약 기준(평가 seed 8, 학습 평가와 같은 설정, `runs/safe_pick_main/ppo_*`): Phase 2 UDR 정책 drop 평균 9.7 ± 0.3, CVaR10 33.1, 고정 영역(질량 ≥ ×4.17, μ ≤ 0.75) 성공률 0.36; Phase 2 RSDR(J = 보상, (a)) 정책 drop 6.7 ± 0.4, CVaR10 24.2, 고정 영역 성공률 0.78, 단 table_force 6.0 ± 1.0(UDR 3.0). 즉 보상 기준 RSDR만으로 drop 꼬리가 이미 줄지만 테이블 접촉이 두 배.

### 10.3 Gate pilot (seed 0, 1000 iteration; `runs/safe_pick_pilots.sh`)
학습 안 된 정책은 테이블을 episode당 20–60 step 누름 → λ_table_force가 처음 두 번의 갱신에서 ~4로 뜀(lr 0.05). Phase 2에서 잡기는 iteration 750–1000 사이에 처음 나타났으므로, 큰 초기 λ가 잡기 학습을 막는지 먼저 확인: PPO-Lag + UDR(λ lr 0.05 / 0.01), CaT + UDR, PPO-Lag + RSDR(cost score).
| arm | 500: 성공 | 1000: return | 1000: 성공 | 1000: drop 평균 / CVaR10 | 1000: table 평균 | λ_drop / λ_table (1000) |
|---|---|---|---|---|---|---|
| Lag + UDR, λ lr 0.05 | 0 | 215.8 | 0.71 | 6.12 / 17.9 | 0.007 | 2.68 / 1.14 (table 최대 9.4 @300) |
| Lag + UDR, λ lr 0.01 | 0.34 | 215.9 | 0.74 | 5.44 / 14.1 | 0.003 | 1.03 / 2.64 (table 최대 4.2) |
| CaT + UDR | 0 | 150.0 | **0** | 0.00 / 0.00 | 0.005 | – |
| Lag(0.05) + RSDR (c) cost score | 0.22 | 192.3 | 0.56 | 3.80 / 10.5 | 0 | 3.05 / 3.41 |
| Lag(0.05) + dual-β cost GMMVI (d) | 0 | 189.0 | 0.55 | 3.25 / 8.32 | 0 | 4.00 / 3.01 |

(평가: ξ 1024개(Sobol) × seed 8, 비용 = episode당 위반 step 수, 예산 drop 5 / table 1. 참고: 제약 없는 Phase 2 정책은 drop 평균 9.7(UDR) / 6.7(RSDR).)
- **CaT는 탈락**: 1000 iteration까지 잡기가 한 번도 안 나옴(return 150에서 정체). 낙하·테이블 접촉 때 soft termination이 들어 올리기 시도 자체를 벌함. 본 실험에서 뺌.
- **λ lr 0.01 선택**: 학습 초기 테이블 누르기로 lr 0.05에서는 λ_table이 9까지 올라 잡기가 늦게 나타남(500에서 성공 0 vs 0.34). 1000에서는 둘 다 성공 0.7대, drop은 0.01이 조금 낮음. 둘 다 drop 평균이 아직 예산 5 근처/위(수렴 중).
- dual-β pilot(λ lr 0.05): 사용한 C의 EMA ≈ 1–2 < budget 6이라 violation이 −0.05에 붙어 β가 갱신마다 0.25%씩 줄어듦(1.0 → 0.90 @ iteration 574). 잡기가 나타난 뒤(~590) 학습 중 C의 EMA가 예산 6 근처(5.7–6.8)에서 오가며 β는 0.90 → 0.93(@1000)으로 조금 회복. 1000에서 drop 평균 3.25, CVaR10 8.3으로 pilot 중 가장 낮지만 성공률도 0.55로 (c)와 비슷하게 UDR보다 낮음(seed 1개). 잡기 전에는 비용이 예산 아래이므로 cost 쪽으로 덜 기울어짐. gym-f1처럼 budget 0이면 같은 구간에서 β가 계속 올라감(`--agent.rsdr.cost-beta-budget 0`).

### 10.4 본 실험 (`runs/safe_pick_main.sh`, 3 seed × 2000 iteration, λ lr 0.01)
lag_udr, lag_rsdr_lagscore (b), lag_rsdr_costscore (c), lag_rsdr_dualcost (d). 비교 기준: 제약 없는 Phase 2 정책(ppo_udr, ppo_rsdr_rewardscore, `check_safe_pick_xi.py --main`). `compare_safe.py --task pick --root runs/safe_pick_main --final-iter 2000 --reference lag_udr` → `phase3_safe_pick.json`. 평가: ξ 1024개(Sobol) × seed 8, seed 평균 후 ξ에 대해 통계, 3 seed의 평균 ± 표준편차.

| config | return 평균 | return CVaR10 | 성공 | corner 성공 | drop 평균 | drop CVaR10 | drop 예산(5) 초과율 | table 평균 | split-half r |
|---|---|---|---|---|---|---|---|---|---|
| PPO + UDR (제약 없음) | 275.5±0.3 | 148.6±1.6 | 0.92 | 0.36 | 9.71 | 33.1 | 0.51 | 3.04 | 0.92 |
| PPO + RSDR reward (제약 없음) | 273.2±6.5 | 177.8±9.9 | 0.96 | 0.78 | 6.73 | 24.2 | 0.44 | 5.96 | 0.77 |
| Lag + UDR | 219.7±4.0 | 137.4±1.3 | 0.71±0.03 | 0.04 | 5.51±0.09 | 14.2±0.6 | 0.46 | 0.005 | 0.76 |
| Lag + RSDR (b) Lagrangian score | 202.8±8.6 | 129.0±3.0 | 0.62±0.03 | 0.00 | 5.62±0.27 | 15.4±2.3 | 0.43 | 0.001 | 0.75 |
| Lag + RSDR (c) cost score | 176.1±15.8 | 123.3±4.5 | 0.45±0.12 | 0.00 | 2.28±0.29 | 8.7±1.0 | 0.19 | 0.000 | 0.66 |
| Lag + dual-β cost GMMVI (d) | 176.7±12.7 | 123.8±5.7 | 0.45±0.09 | 0.00 | 3.19±0.30 | 11.0±0.5 | 0.25 | 0.008 | 0.69 |
| Lag + 정규화 dual-β (d′) | 193.9±10.2 | 128.3±4.7 | 0.56±0.09 | 0.01 | 3.39±1.52 | 10.2±2.0 | 0.30 | 0.000 | 0.71 |
| Lag + 길이 정규화 dual-β (d″) | 182.2±12.0 | 127.7±1.2 | 0.49±0.10 | 0.01 | 2.25±0.69 | 8.4±1.7 | 0.20 | 0.000 | 0.68 |

drop 비용(ξ 구간별, seed 평균; 행 = 마찰 [0.5, 0.75) / [0.75, 1.0) / [1.0, 1.25], 열 = 질량 배율 [0.5, 2.33) / [2.33, 4.17) / [4.17, 6]):

| config | 미끄러움 | 중간 | 마찰 큼 |
|---|---|---|---|
| PPO + UDR | 2.1 / 17.4 / 19.5 | 0.7 / 7.2 / 26.3 | 0.2 / 2.8 / 11.2 |
| Lag + UDR | 3.6 / 10.5 / 1.7 | 2.0 / 8.2 / 9.4 | 0.9 / 5.0 / 8.2 |
| Lag + RSDR (c) | 0.6 / 5.4 / 0.4 | 0.2 / 4.0 / 4.0 | 0.1 / 1.4 / 4.4 |
| Lag + dual-β (d) | 1.5 / 7.6 / 0.6 | 0.6 / 6.0 / 4.8 | 0.4 / 2.3 / 5.0 |
| Lag + dual-β (d′) | 1.6 / 6.9 / 1.0 | 1.0 / 5.2 / 6.1 | 0.5 / 2.5 / 5.6 |
| Lag + dual-β (d″) | 0.4 / 5.7 / 0.9 | 0.2 / 3.8 / 4.7 | 0.1 / 1.0 / 3.4 |

학습 끝(마지막 50 iteration) 학습 분포에서의 episode drop 비용과 λ:

| config | seed 0 / 1 / 2: 학습 drop | λ_drop | β(d) |
|---|---|---|---|
| Lag + UDR | 5.39 / 5.41 / 5.27 | 1.88 / 1.01 / 1.32 | |
| Lag + RSDR (b) | 4.41 / 3.26 / 4.35 | 1.32 / 0.29 / 0.73 | |
| Lag + RSDR (c) | 5.08 / 4.93 / 4.98 | 8.56 / 2.20 / 2.44 | |
| Lag + dual-β (d) | 5.63 / 2.52 / 4.46 | 7.20 / 3.90 / 2.53 | 1.128 / 1.028 / 1.054 |
| Lag + dual-β (d′) | 4.49 / 6.07 / 4.76 | 3.95 / 2.16 / 2.95 | −8.32 / −0.79 / −4.61 |
| Lag + dual-β (d″) | 4.62 / 4.86 / 4.62 | 4.15 / 2.66 / 4.07 | −5.09 / −4.45 / −6.44 |

관찰:
- **모든 제약 정책이 corner(가장 무겁고 미끄러운 상자)를 포기함**: corner 성공 0–0.04, corner 비용도 낮음(들지 않으면 떨어뜨릴 일도 없음). PPO-Lag는 ξ 평균 제약이라 가장 어려운 ξ를 버리는 것이 가장 싼 해법. 제약 없는 RSDR 정책(corner 성공 0.78)과 정반대.
- **(c), (d)는 uniform 평가에서 drop이 UDR의 41% / 58%**(CVaR10 61% / 77%), 예산 초과율도 0.19 / 0.25 vs 0.46. 대신 return −20%, 성공 0.45 vs 0.71.
- **하지만 이것은 더 엄격한 유효 예산 때문일 수 있음**: (c)는 학습 분포 q에서 drop ≈ 5(예산)에 정확히 맞춤. q가 비용이 큰 ξ로 기울어 있으므로 uniform에서는 같은 정책의 비용이 2.3. 즉 (c), (d)는 "q에서 예산 5"를 지켰고 이는 "uniform에서 예산 ≈ 2.3–3.2"와 비슷함. 같은 uniform 비용 수준의 UDR과 비교해야 RSDR의 이득(같은 비용에서 return/성공이 더 높은지)을 판단할 수 있음 → §10.5.
- (b)는 UDR과 비용이 같고 return·성공만 낮음: Lagrangian score에서는 sampler가 비용이 아니라 "성공 못 하는 ξ"(return이 낮은 무거운 상자)로 가는데, 그 ξ는 제약 정책이 이미 포기한 곳이라 얻는 것이 없음.
- sampler 질량: (c) corner에 0.019, ESS 0.33; (d) corner 0.009, ESS 0.08. 둘 다 corner(비용 ≈ 0, 정책이 포기)가 아니라 중간 질량 × 미끄러운 영역(비용 최대 구간)으로 감. (d)의 β는 끝에 1.03–1.13(2000 iteration = 갱신 160번).
- (d′), (d″)의 β(정규화 단위, 시작 −6)는 실제로 움직임: (d′) s0 −6.3 → −5.2 → −8.6 → −8.3, s1 −5.7 → −3.5 → −1.3 → −0.8, s2 −6.3 → −3.9 → −2.9 → −4.6; (d″) s0 −6.3 → −3.7 → −4.6 → −5.1, s1 −5.7 → −3.0 → −4.4 → −4.5, s2 −6.3 → −4.1 → −5.3 → −6.4 (갱신 0 / ~20 / ~40 / ~80 / 160). 6 run 모두 끝에 q에서의 비용 EMA ≈ budget(0.94–1.09). (d′) s1은 초반 비용이 budget의 0.2배라 β가 −0.8까지 줄어 q가 거의 uniform(ESS 765/1024)이 되고 결과도 Lag + UDR과 비슷(drop 5.5). (d″)는 β가 −4.5 ~ −6.4에 머물러 3 seed가 고름. q ESS: (d) 2 / 2 / 247, (d′) 173 / 765 / 212, (d″) 242 / 374 / 202 → 정규화로 q 붕괴는 사라짐.
- split-half r 0.66–0.76: ξ별 비용은 ξ가 좌우함(SafeReach의 ≈ 0과 다름). 이 태스크에서는 RSDR 효과를 판정할 수 있음.

### 10.5 같은 예산 비교 (`runs/safe_pick_budget.sh`, Lag + UDR, drop 예산 3.5 / 2.5, 3 seed × 2000)
| config | return 평균 | return CVaR10 | 성공 | drop 평균 | drop CVaR10 | 예산(5) 초과율 |
|---|---|---|---|---|---|---|
| Lag + UDR, 예산 5 | 219.7±4.0 | 137.4±1.3 | 0.71±0.03 | 5.51±0.09 | 14.2±0.6 | 0.46 |
| Lag + UDR, 예산 3.5 | 205.9±7.2 | 135.9±1.7 | 0.65±0.04 | 4.75±0.62 | 11.3±1.0 | 0.44 |
| Lag + UDR, 예산 2.5 | 187.9±15.0 | 134.0±1.4 | 0.52±0.14 | 3.11±1.12 | 8.1±2.1 | 0.31 |
| Lag + RSDR (c), 예산 5 | 176.1±15.8 | 123.3±4.5 | 0.45±0.12 | 2.28±0.29 | 8.7±1.0 | 0.19 |
| Lag + dual-β (d), 예산 5 | 176.7±12.7 | 123.8±5.7 | 0.45±0.09 | 3.19±0.30 | 11.0±0.5 | 0.25 |
| Lag + dual-β (d′), 예산 5 | 193.9±10.2 | 128.3±4.7 | 0.56±0.09 | 3.39±1.52 | 10.2±2.0 | 0.30 |
| Lag + dual-β (d″), 예산 5 | 182.2±12.0 | 127.7±1.2 | 0.49±0.10 | 2.25±0.69 | 8.4±1.7 | 0.20 |

UDR 예산 sweep 9개 run(seed별)으로 drop 평균에 대한 직선을 맞추고, 같은 drop 평균에서 RSDR run이 그 직선보다 얼마나 위/아래인지(잔차, seed별):

| 지표 | UDR 직선 | UDR 잔차 sd | (c) 잔차 | (d) 잔차 | (d′) 잔차 | (d″) 잔차 |
|---|---|---|---|---|---|---|
| return 평균 | 12.9·drop + 147.1 | 3.3 | −0.3 (−21.6, +10.1, +10.4) | −11.5 (−27.7, −7.6, +0.8) | +3.2 (+6.1, −12.5, +16.1) | +6.1 (−4.4, +17.4, +5.2) |
| 성공 | 0.09·drop + 0.20 | 0.03 | +0.02 (−0.13, +0.09, +0.12) | −0.06 (−0.17, −0.04, +0.03) | +0.03 (+0.03, −0.05, +0.12) | +0.06 (+0.05, +0.13, +0.01) |
| return CVaR10 | 1.44·drop + 129.4 | 1.1 | **−9.3** (−15.3, −7.3, −5.3) | **−10.2** (−15.2, −13.5, −1.8) | **−6.0** (−8.9, −2.6, −6.4) | **−5.0** (−7.2, −3.9, −3.7) |
| drop CVaR10 | 2.25·drop + 1.2 | 0.7 | **+2.4** (+1.9, +2.3, +3.0) | **+2.6** (+2.2, +2.2, +3.5) | +1.4 (+2.2, −0.7, +2.8) | **+2.2** (+1.8, +2.7, +1.9) |

- **결론: SafePickCube에서 cost 결합 RSDR (c), (d)의 비용 감소는 UDR의 예산을 낮춘 것과 같고, 그 이상의 이득은 없음.** 같은 평균 drop에서 return 평균·성공은 UDR과 구별되지 않거나((c)) 낮음((d)), return CVaR10(ξ 하위 10%)과 drop CVaR10(ξ 상위 10%)은 6 run 모두 UDR 직선보다 나쁨(UDR 잔차 sd의 ~3–9배).
- 즉 sampler가 비용이 큰 ξ에 질량을 몰아도 정책의 최악 ξ 비용은 줄지 않고(오히려 늘고), 평균 제약이 q에서 걸리는 만큼 전체가 더 보수적이 될 뿐. Lagrangian 제약이 ξ 평균 하나라서, sampler가 어디로 가든 정책은 "q에서 평균 예산"만 맞추면 됨 — 최악 ξ를 직접 제약하려면 ξ별 제약(exact-penalty dual 등, §9)이 필요.
- 한계: seed 3개, UDR 예산 2.5에서 seed 간 차이 큼(drop 1.7–4.4). 직선 근사는 drop 1.7–5.6 범위 안에서만.
- (d′), (d″): 정규화로 (d)보다 나아짐(return 평균 잔차 −11.5 → +3.2 / +6.1, CVaR10 잔차 −10.2 → −6.0 / −5.0). 평균·성공은 UDR 직선과 구별 안 됨(잔차가 seed 간 ±15라 UDR sd 3.3 대비 판단 불가). 하지만 return CVaR10은 6 run 모두 여전히 UDR 직선 아래(UDR sd의 2.4–8배), drop CVaR10도 6 run 중 5개가 위. 결론은 그대로: 고정된 최악 ξ에서는 UDR 예산 조정보다 나쁨. (d″)의 길이 정규화는 (d′)와 통계적으로 구별되지 않음(차이는 seed 간 편차 안, β 궤적만 더 고름).

### 10.6 sampler 분포 q에서의 평가 (`scripts/safe_pick_qeval.py`)
PPO-Lag의 λ는 학습 episode(전부 q에서 추첨)의 비용 평균으로 갱신되므로 제약은 E_q[C] ≤ d (gym-f1 cost-only도 같음: 모든 env가 cost sampler). 그래서 uniform이 아니라 q에서도 비교: 각 RSDR run의 마지막 q(평가 점 1024개의 self-normalized 가중치)로 모든 정책의 drop / return / 성공을 가중 평균.
- 마지막 q의 위치(질량 배율 평균, 범위 0.5–6, uniform 평균 3.25): (c) 1.1 / 2.0 / 2.2 (ESS 10 / 502 / 506), (d) 3.0 / 0.66 / 2.1 (ESS 2.0 / 2.3 / 247). 대부분 가볍거나 중간 상자 쪽, corner(무겁고 미끄러움)가 아님.
- **마지막 q는 마지막 정책에게 적대적이지 않음**: 6 run 모두 자기 q에서의 drop이 uniform보다 낮음((c) 0.13 / 0.66 / 0.92 vs uniform 2.25 / 1.95 / 2.65; (d) 4.08 / 0.18 / 0.62 vs 3.06 / 3.60 / 2.91). sampler가 정책이 떨어뜨리는 ξ로 가면 정책은 그 ξ에서 들기를 포기해 비용을 없애고(corner 성공 0), q는 한 박자 늦게 따라감.
- 자기 q에서 UDR 예산 sweep(9 run) 직선 대비 잔차: q가 넓게 남은 3 run((c) s1, s2, (d) s2)은 return +29 / +47 / +58, 성공 +0.22 / +0.35 / +0.41 (UDR 잔차 sd 12–14, 0.05–0.06)로 UDR보다 좋음. q가 무너진 run((c) s0 ESS 10: −68 / −0.44; (d) s0 ESS 2: −43 / −0.18; (d) s1 ESS 2: −11 / +0.03)은 나쁘거나 같음. 단 RSDR 정책의 q-비용이 UDR 범위 밖(더 낮음)이라 직선 외삽이고, q는 그 RSDR 정책의 학습 분포라 그 정책에 유리함.
- (d′), (d″)의 마지막 q: 질량 배율 평균 (d′) 1.7 / 2.5 / 2.4, (d″) 1.4 / 1.8 / 1.8, ESS (d′) 173 / 765 / 212, (d″) 242 / 374 / 202 — 6 run 모두 넓게 유지. 자기 q에서 drop은 역시 uniform보다 낮음((d′) 0.08 / 4.69 / 0.58 vs 2.15 / 5.53 / 2.48; (d″) 0.40 / 0.72 / 0.07 vs 2.88 / 2.60 / 1.28). 자기 q에서 UDR 직선 대비 return 잔차 (d′) +32 / −14 / +72, (d″) +5 / +32 / +18 (UDR sd 7–21), 성공 (d′) +0.26 / −0.07 / +0.47, (d″) +0.17 / +0.23 / +0.16. q가 거의 uniform이 된 (d′) s1만 UDR보다 나쁨. 6 run 중 5개가 q 기준으로 UDR보다 좋거나 비슷(외삽·자기 분포라 유리하다는 단서는 위와 같음).
- 정리: "q에서 예산"은 지켜졌고(학습 중 ≈ 5, 평가 0.1–4.1), q가 넓게 유지된 run에서는 q 기준으로 UDR보다 나은 trade-off. 하지만 q가 정책을 따라다니며 바뀌므로 그 보장이 고정된 어려운 ξ 집합에 대한 것은 아니고, 고정된 최악 분포(ξ 상위 10%, CVaR10 = 밀도가 uniform의 10배 이하인 모든 q 중 최악)에서는 §10.5처럼 UDR보다 나쁨.


### 10.7 gym-f1 PPO-Lag 설정 (G), ξ별 multiplier (X), sampler 늦은 시작 (`runs/safe_pick_gymf1.sh`, `safe_pick_gymf1_rest.sh`, `safe_pick_late.sh`; 3 seed × 2000)
설정 (모두 `safe/ppo.py`·`rl/` add-on 옵션, 기본값은 기존 동작):
- **(G)** gym-f1 `configs/base.yaml`의 PPO-Lag: 목적 A_r − λ·Ã_c (cost advantage 표준화, std floor 0.001, (1+λ) 나눗셈 없음), λ ← clip(λ + 0.1·(EMA_0.5(J_c) − d), 0, 100), λ₀ 2, λ 한 step에 완료 episode ≥ 384, cost γ 0.9999, time-out에서 cost bootstrap 없음. **차이 하나**: 위반 (J_c − d)를 ±1로 clip(`lagrangian_violation_clip`). gym-f1의 비용은 0/1 충돌(예산 0)이라 위반이 step당 ≤ 1인데, 여기 비용은 위반 step 수(학습 초 table 99–150)라 원본 그대로는 λ_table이 2 → 9–16으로 튀고 표준화된 cost advantage가 이를 증폭해 500–750 iteration까지 성공 0(기존 0.40). 실패 로그 `runs/safe_pick_gymf1_verbatim_failed.out`. Advantage 정규화는 rollout 단위(gym-f1은 minibatch, 그쪽 주석도 rollout 권장).
- **(X)** = (G) + ξ별 multiplier λ_k(ξ) = clip(MLP(ξ̃), 0, λ_max) (64-64 ELU, 마지막 층 0 초기화·bias λ₀). 함수 dual step: 완료 episode마다 목표 clip(λ(ξ_i) + lr·clip(C_i − d, ±1), 0, max)에 MLP를 회귀(Adam 200 step). 각 transition은 자기 episode ξ의 λ를 씀. MLP가 상수면 (G)의 스칼라 갱신과 같음. Episode별 ±1 clip 때문에 λ(ξ)는 그 ξ 비용의 평균이 아니라 **중앙값 비슷한 것**(비용 > d인 episode 비율 > ½이면 증가)을 제약함.
- **늦은 시작** (`RsdrCfg.sampler_start_success`, `samplers.base.DelayedSampler`): 학습 episode 성공률(mjlab `Metrics/lift_height/episode_success`, 4096 episode 이상)이 0.05에 닿을 때까지 UDR, 그 뒤 (d″). 그 전엔 GMM·β dual 갱신 없음(초기값 유지), 전환 때 진행·대기 중인 uniform episode는 GMMVI 갱신에서 제외(세대 번호를 max_lag 너머로 이동) → 첫 GMM 갱신은 전환 후 1–2 episode(13–25 iteration) 뒤. 전환 iteration: 원래 설정 388 / 475 / 388, (G) 550 / 1125 / 1263.

결과 (UDR 직선 = §10.5의 원래 PPO-Lag 예산 sweep 9 run; 잔차는 seed 평균, 괄호는 seed별):

| config | 성공 | drop 평균 | table | drop CVaR10 | return 평균 잔차 | return CVaR10 잔차 | drop CVaR10 잔차 | 마지막 q ESS |
|---|---|---|---|---|---|---|---|---|
| Lag + UDR | 0.71 | 5.51 | 0.01 | 14.2 | +1.6 | +0.1 | +0.6 | – |
| Lag + (d″) | 0.49 | 2.25 | 0.00 | 8.4 | +6.1 | **−5.0** (−7.2, −3.9, −3.8) | **+2.2** | 242 / 374 / 202 |
| Lag + (d″) 늦은 시작 | 0.48 | 2.26 | 0.00 | 9.0 | +5.4 | **−6.8** (−8.2, −6.8, −5.4) | **+2.7** | 120 / 160 / 10 |
| (G) + UDR | 0.63 | 4.17 | 0.01 | 11.2 | +8.4 | **+3.8** (+5.4, +5.2, +0.8) | +0.6 | – |
| (G) + (d″) | 0.52 | 3.12 | 0.06 | 8.9 | +8.9 | **+3.4** (+4.5, +2.4, +3.4) | +0.7 | 741 / 958 / 956 |
| (G) + (d″) 늦은 시작 | 0.55 | 4.05 | 0.05 | 9.9 | −9.1 | **−4.6** (−2.9, −1.6, −9.2) | −0.4 | 240 / 169 / 25 |
| (X) + UDR | 0.50 | 3.10 | **0.50** | 8.4 | +4.1 | +2.6 | +0.3 | – |
| (X) + (d″) | 0.56 | 3.96 | **0.61** | 12.1 | +8.8 | −1.1 | +2.0 | 44 / 12 / 658 |

(UDR 잔차 sd: return 평균 3.3, return CVaR10 1.1, drop CVaR10 0.7.)

- **(G)는 PPO-Lag 자체를 낫게 함**: UDR에서 drop 4.2(예산 5보다 보수적)인데 같은 drop의 원래 UDR보다 return CVaR10 +3.8(3 seed 모두 +), return 평균 +8.4 → trade-off 곡선이 위로 이동. grasping은 늦음(학습 성공 0.05 도달 477 / 866 / 1098 vs 원래 403–695). 단 (G)의 예산 sweep은 없어서 (G) 안의 비교는 "곡선이 평행 이동"이라는 가정 아래서만.
- **(G) + (d″) ≈ (G) + UDR**: 원래 설정의 CVaR10 손해(−5.0)가 사라졌지만(+3.4), 이유는 sampler가 거의 꺼졌기 때문 — β가 −6에서 −1.3 / −0.11 / −0.16으로 줄고(정책 비용이 예산보다 낮아 dual이 β를 0 쪽으로) 마지막 q ESS 741–958(거의 uniform).
- **늦은 시작은 이득 없음**: 원래 설정에서 평균은 (d″)와 같고 최악 ξ는 약간 나쁨(차이는 seed 간 편차 크기). (G)에서는 오히려 나빠짐(return CVaR10 +3.4 → −4.6). 원인은 β: 처음부터 켜면 grasping 전(비용 대부분 table, 금방 예산 아래)에 β가 0 쪽으로 줄어 있는데, 늦게 켜면 β가 초기값 −6에서 바로 drop 비용(예산 위)을 만나 −8 – −12로 커짐(원래 설정 마지막 β: 처음부터 −5.1 / −4.5 / −6.4, 늦은 시작 −7.6 / −8.2 / −9.2; (G) 처음부터 −1.3 / −0.1 / −0.2, 늦은 시작 −11.5 / −9.6 / −7.5). 즉 늦은 시작의 효과는 "더 센 sampler"이고, 세질수록 고정된 최악 ξ 지표가 나빠지는 §10.5의 경향과 같음. 학습 초 비용이 ξ와 무관한 노이즈라서 손해가 생긴 것은 아님.
- **(X)는 최악 ξ를 개선하지 못함**: drop CVaR10 잔차 +0.3 / +2.0으로 UDR과 같거나 나쁨. table_force 비용이 다시 생김(0.3–0.9; 원래·G ≤ 0.06): 마지막에 λ_table(ξ) > 0.1인 ξ 비율 7% / 27% / 15%(X + UDR) — episode별 ±1 clip 갱신이 중앙값처럼 움직여, 대부분 ξ에서 table 위반 episode가 절반 미만이면 λ가 0으로 내려감. λ_drop(ξ)는 64–100%의 ξ에서 > 0.1, 최대 2.0–5.3으로 ξ 따라 갈리긴 하지만 평균 위반이 아닌 다수결을 제약하므로 꼬리(최악 ξ)는 그대로. 최악 ξ를 제약하려면 clip 없이 episode 비용 평균에 대한 ξ별 dual(또는 CVaR 제약)이 필요한데, 그러면 원본 (G)처럼 큰 비용 단위에서 λ가 튐 → 비용을 rate로 정규화한 뒤 시도할 일.
- **β 상한 sweep** (`runs/safe_pick_betacap.sh`; (G) + (d″) + 늦은 시작, |β| ≤ 1 / 2 / 4 = dual 하한 1 / 0.5 / 0.25, β 초기값 = −상한; 전환 iteration 675–1650):

| |β| 상한 | 마지막 β | 마지막 q ESS | 성공 | drop 평균 | return 평균 잔차 | return CVaR10 잔차 | drop CVaR10 잔차 |
|---|---|---|---|---|---|---|---|
| 0 (= (G) + UDR) | – | 1024 | 0.63 | 4.17 | +8.4 | +3.8 (+5.4, +5.2, +0.8) | +0.6 |
| 1 | −0.9 / −0.7 / −0.7 | 930 / 937 / 972 | 0.49 | 2.38 | +11.0 | +3.3 (+5.2, +3.7, +1.0) | +0.2 (+0.2, −0.3, +0.7) |
| 2 | −1.5 / −1.5 / −2.0 | 809 / 755 / 713 | 0.51 | 2.95 | +9.4 | +2.9 (+4.1, +2.2, +2.4) | +0.9 |
| 4 | −3.5 / −3.7 / −3.5 | 632 / 480 / 645 | 0.41 | 2.44 | +3.4 | −1.6 (−1.3, +0.4, −3.9) | +0.2 |
| 없음 | −11.5 / −9.6 / −7.5 | 240 / 169 / 25 | 0.55 | 4.05 | −9.1 | −4.6 | −0.4 |

  약하게 할수록 (G) + UDR 쪽으로 돌아옴(return CVaR10 −4.6 → −1.6 → +2.9 → +3.3 vs UDR +3.8). 상한 1은 drop 평균을 4.2 → 2.4로 낮추면서 (G) 곡선 위에 머묾(= (G)에서 예산을 낮춘 것과 같은 효과로 보임), drop CVaR10 잔차 +0.2는 (G) + UDR +0.6보다 낮지만 차이 0.4 < UDR 잔차 sd 0.7. **UDR을 넘는 상한은 없음** — 약화는 손해를 없애지만 이득을 만들지는 않음. q는 상한과 무관하게 가볍거나 중간 상자 쪽(질량 평균 2.1–3.0)으로만 기울고 corner로 가지 않음(corner 성공 0.004–0.017).
- **gym-f1식 scale sweep** (`runs/safe_pick_scale.sh`; 원래 PPO-Lag + (d″) + 늦은 시작): 세기는 score scale이 정하고(log target = β·scale·C̃), β는 −1에서 시작해 budget dual이 gym-f1 값(lr 0.05, clip 0.05 → 갱신마다 ±0.25%, 양방향, λ ∈ [1e-3, 1e3])으로 천천히만 조절. log dual에서는 scale과 β 초기값이 같은 손잡이라, 이 설정은 "세기 고정 + 제약에 따른 미세 조절". 전환 iteration: scale 1 338 / 475 / 450, scale 2 400 / 438 / 413. 마지막 β −0.98 – −1.10(그대로), q에서의 비용 EMA 0.92–1.11 × budget. 잔차는 원래 UDR 직선 기준:

| 설정 (원래 PPO-Lag) | 세기 (낙하 1번당 log target) | 마지막 q ESS | q 질량 평균 | 성공 | drop 평균 | return 평균 잔차 | return CVaR10 잔차 | drop CVaR10 잔차 |
|---|---|---|---|---|---|---|---|---|
| UDR (예산 5) | – | 1024 | 3.25 | 0.71 | 5.51 | +1.6 | +0.1 (+1.7, −0.2, −1.2) | +0.6 |
| scale 1 | ≈ +1.7 | 756 / 784 / 787 | 2.5 | 0.56 | 3.57 | +2.9 | −2.9 (−1.0, −3.1, −4.6) | +1.8 (+3.4, +0.4, +1.6) |
| scale 2 | ≈ +3.3 | 496 / 507 / 471 | 1.9–2.0 | 0.54 | 3.08 | −1.6 | −8.5 (−8.7, −9.4, −7.3) | +2.4 (+2.4, +2.8, +2.1) |
| scale 6 | ≈ +10 | 229 / 198 / 309 | 1.2–1.8 | 0.46 | 2.56 | −2.3 | −6.6 (−6.0, −7.2, −6.7) | +2.3 (+2.9, +2.1, +2.0) |
| scale 12 (gym-f1의 사건당 +20) | ≈ +20 | 221 / 136 / **1** | 2.0 / 2.0 / 0.5 | 0.48 | 2.67 | −0.2 | −9.9 (−10.2, −8.3, −11.1) | +2.4 (+2.2, +2.3, +2.8) |
| (d″) 처음부터 (β −6 → −4.5 – −6.4) | ≈ +10 | 242 / 374 / 202 | – | 0.49 | 2.25 | +6.1 | −4.9 | +2.1 |
| (d″) 늦은 시작 (β −6 → −7.6 – −9.2) | ≈ +10 → +15 | 120 / 160 / 10 | 1.4–2.0 | 0.48 | 2.26 | +5.4 | −6.8 | +2.7 |

  - β는 scale 6 / 12에서도 −0.96 – −1.09에 머묾(갱신 121–133번 × 최대 ±0.25%, 그리고 PPO-Lag의 λ가 q 아래 비용을 예산에 맞추므로 sampler dual이 보는 EMA가 0.7–1.3 × budget, 중앙값 ≈ 1). 즉 이 sweep은 "β 고정, 세기 = scale". 세기를 올려도 최악 ξ는 좋아지지 않음: return CVaR10 잔차 −2.9(1) → −8.5(2) → −6.6(6) → −9.9(12), 12개 run 모두 음수. scale 12 seed 2는 q가 가장 가벼운 상자 한 점(질량 배율 0.5, ESS 1)으로 무너짐. 자기 q 아래에서는 scale 12 정책이 UDR보다 return 잔차 +56 / +51(seed 0, 1)로 훨씬 좋음 → 세기를 높일수록 "자기 분포에서는 더 좋고 고정된 최악 ξ에서는 더 나쁨".
  - 원래 PPO-Lag에서는 **scale 1(ESS 약 775, 가장 약한 sampler)도 최악 ξ에서 손해**: return CVaR10 잔차 3 seed 모두 음수(평균 −2.9 = UDR sd의 2.7배), drop CVaR10도 +1.8. (G)에서 같은 세기(|β| ≤ 1)가 (G) + UDR과 구별되지 않았던 것(+3.3 vs +3.8)과 다름. scale 2는 −8.5로 β가 −8까지 커진 늦은 시작(d″)과 같은 수준.
  - q는 질량이 가벼운 쪽(질량 배율 평균 2.5 / 1.9 vs uniform 3.25)으로 기울고, corner(무겁고 미끄러운 1/9, uniform 질량 0.11)에는 0.05 / 0.02만 둠. 정책이 corner에서 들기를 포기하면 낙하 비용이 0이라 cost sampler에게 corner는 "안전한" 영역. 그래서 cost 점수로 고른 q는 return이 가장 낮은 ξ에서 오히려 멀어지고, E_q[drop] ≤ 5가 uniform 기준보다 엄격해져 정책이 덜 잡고(drop 3.1–3.6, 성공 0.54–0.56) corner 학습량도 줄어듦.
  - 자기 q 아래 평가(`safe_pick_qeval.py`)에서는 반대: scale 2 정책의 E_q[drop] 1.28 / 1.04 / 0.78이 같은 q 아래 UDR 정책들(1.3–4.2)보다 낮고, return 잔차 +18 / +31 / +23(UDR sd 13–14), 성공 +0.15 – +0.23. 즉 sampler는 자기가 고른 분포에서는 제 역할을 하지만, 그 분포가 고정된 최악 ξ(return 기준)와 어긋남.
- 정리: SafePickCube에서 RSDR cost sampler는 PPO-Lag 설정(원래 / G), 시작 시점(처음 / grasping 후), 세기(β 상한, gym-f1식 scale), 제약 형태(평균 / ξ별 중앙값)를 바꿔도 고정된 최악 ξ에서 UDR보다 나은 적이 없음. 가장 좋은 최악 ξ 결과는 sampler가 사실상 uniform인 (G) + UDR / (G) + (d″) / |β| ≤ 1.

### 10.8 reward 점수 RSDR + 제약의 기준 분포 (uniform IW)
- 왜 cost sampler가 안 되나(§10.7): PPO-Lag는 UDR에서도 corner를 포기함(corner 성공 0.04, 무제약 PPO 0.36). 포기한 corner는 낙하 비용 ≈ 0이라 cost 점수는 그곳을 "안전"으로 봄. 또 J_c는 학습 episode(ξ ~ q)로 재므로 제약이 E_q[C] ≤ d가 되어 sampler가 예산의 의미를 바꿈.
- 구현 (`safe/ppo.py`, `rl/vecenv.py`; RSL-RL·mjlab 그대로): `RsdrVecEnv`가 env마다 ξ를 뽑은 sampler 상태의 log q(ξ)를 저장하고 `log_importance_weight()` = log U − log q를 줌. `--agent.algorithm.cost-importance-weighting True`면 w = U/q(상한 `cost_iw_clip` 10)로 J_c = Σ w C / Σ w(자기정규화, E_U[C] 추정), cost advantage × w / mean(w). reward 쪽은 q 그대로(RSDR 목적). 단위 테스트: E_U[C] = 5 / E_q[C] = 8 예제에서 각각 회복.
- 실행 (`runs/safe_pick_iw.sh`): 원래 PPO-Lag + Phase 2 sampler(GMMVI, β −10, reward 점수, 처음부터), IW 없음(`lag_rsdr_rewardscore`) / 있음(`lag_rsdr_rewardscore_iw`), 3 seed씩. 잔차는 원래 UDR 직선 기준(UDR sd: return 평균 3.3, CVaR10 1.1, drop CVaR10 0.7).

| 설정 (원래 PPO-Lag) | q ESS | q 질량 평균 / corner 질량 | 성공 | corner 성공 | drop 평균 | return 평균 잔차 | return CVaR10 잔차 | drop CVaR10 잔차 |
|---|---|---|---|---|---|---|---|---|
| UDR | 1024 | 3.25 / 0.11 | 0.71 | 0.04 | 5.51 | +1.6 | +0.1 | +0.6 |
| reward RSDR | 620–685 | 4.2–4.4 / 0.23–0.27 | 0.70 | **0.13** (0.15, 0.11, 0.13) | 4.90 | **+16.2** (+20.0, +14.4, +14.1) | **+2.1** (+2.0, +2.6, +1.7) | **+2.9** (+4.0, +2.6, +2.3) |
| reward RSDR + IW | 683–773 | 4.1–4.3 / 0.19–0.22 | 0.63 | 0.08 | 4.37 | +8.0 (+5.6, +5.1, +13.3) | +0.3 (+0.5, −1.5, +1.8) | +1.1 (+1.3, +0.4, +1.7) |
| cost RSDR (d″) | 202–374 | – / 0.00 | 0.49 | 0.01 | 2.25 | +6.1 | −4.9 | +2.1 |
| Lagrangian 점수 (b) | 2–8 | – | 0.62 | 0.00 | 5.62 | −16.7 | −8.5 | +1.5 |

- **reward 점수 RSDR이 Safe pick에서 처음으로 return 쪽에서 UDR을 이김**: q가 무거운 상자로 감(질량 평균 4.3, corner 질량 0.25 = uniform의 2.3배), return 평균 잔차 +16(UDR sd의 5배, 3 seed 모두 +14 이상), return CVaR10 +2.1(1.9배, 3 seed 모두 +1.7 이상), corner 성공 0.04 → 0.13. 평균 drop 4.9로 예산 안.
- **대가는 비용 꼬리**: drop CVaR10 잔차 +2.9(UDR sd의 4배). corner를 다시 시도하면서 낙하가 무겁고 미끄러운 칸에 몰림(drop 표 corner 칸 1.7 → 3.6, 중간 마찰 × 무거운 칸 9.4 → 11.0). 즉 평균 제약 아래에서 "최악 ξ return ↑ ↔ 최악 ξ 비용 ↑" 교환. 무제약 RSDR(corner 성공 0.78)만큼은 회복하지 못함.
- **IW는 효과를 줄임**: 제약을 uniform 기준으로 바꾸자 return 잔차 +16 → +8, CVaR10 +2.1 → +0.3(UDR과 구별 안 됨), drop CVaR10 +2.9 → +1.1, corner 성공 0.13 → 0.08. reward sampler의 q에서는 E_q[drop](평가 6.6–7.2)이 E_U[drop](4.9)보다 커서, IW 없는 제약이 오히려 "어려운 ξ에서의 비용"을 예산으로 묶고 있었음. IW로 그 압력이 uniform 평균으로 희석되며 정책이 UDR 쪽으로 돌아감(IW 가중치 ESS 0.5–0.9, 상한 10에 걸린 비율 < 0.1%라 추정 잡음 탓은 아님). 앞에서 세운 가설("E_q 제약이 sampler를 방해")은 cost sampler에는 맞지만 reward sampler에는 반대.
- 정리: Safe pick에서 RSDR이 작동하려면 점수가 return을 봐야 함(cost / Lagrangian 점수는 실패). reward 점수 RSDR + 평균 PPO-Lag는 최악 ξ return과 corner 성공을 올리지만 최악 ξ 비용을 같이 올림. 두 꼬리를 함께 줄이려면 ξ별 제약이 필요함(§9).

### 10.9 긴 학습 (5000 iteration; `runs/safe_pick_long.sh`, `scripts/safe_pick_trend.py`, `compare_safe.py --task pick --root runs/safe_pick_main --final-iter 5000 --reference lag_udr_long` → `phase3_safe_pick_long.json`)
평가는 같은 Sobol ξ 1024개 × 평가 seed 8개(4개씩 동시), drop/table 예산 5/1이다. Long 비교 JSON에서 SafeReach 기본값이 잘못 쓰였던 corner·비용 표·예산 초과율을 `--task pick`으로 재산출하였다(아래 return·drop·corner 성공의 기존 집계와 일치).

§10.8 reward 점수 RSDR(IW 없음)이 2000 iteration에서 corner 성공이 아직 오르는 중이었으므로 UDR과 함께 3 seed × 5000으로 다시 돌림(설정은 길이만 다름, 6 run 동시 MPS, run당 약 15.7 h).

Corner 성공(질량 ≥ 4.17, 마찰 ≤ 0.75; seed 평균, 괄호는 seed별):

| iteration | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 | 5000 |
|---|---|---|---|---|---|---|---|---|---|
| UDR | 0.033 | 0.047 | 0.054 | 0.038 | 0.030 | 0.018 | 0.037 | 0.030 | 0.030 (.044 .021 .024) |
| reward RSDR | 0.041 | 0.072 | 0.099 | 0.087 | 0.146 | **0.169** | 0.137 | 0.149 | 0.107 (.097 .082 .143) |

- RSDR의 corner 성공은 3000–3500에서 0.15–0.17로 정점, 이후 0.11–0.15에서 오르내리다 4750–5000에 0.11로 약간 내려감. UDR은 2000 이후 0.02–0.05에서 정체(따라오지 않음). 2750 이후 모든 checkpoint에서 RSDR의 가장 낮은 seed > UDR의 가장 높은 seed.

5000 iteration 최종(잔차: §10.5 UDR 예산 sweep(2000 iteration)의 기울기를 쓰되 `lag_udr_long`을 지나도록 평행 이동 — 학습이 길어지며 UDR 곡선이 위로 이동했기 때문(return 평균 219.7 → 231.7). 괄호는 seed별):

| 설정 (원래 PPO-Lag, 5000) | 성공 | corner 성공 | return 평균 | return CVaR10 | drop 평균 | drop CVaR10 | return 평균 잔차 | return CVaR10 잔차 | drop CVaR10 잔차 |
|---|---|---|---|---|---|---|---|---|---|
| UDR | 0.72 | 0.030 | 231.7 | 137.6 | 4.73 | 18.8 | 0 (+5.3, −7.8, +2.4) | 0 (+3.2, −3.8, +0.6) | 0 (+0.5, −1.1, +0.6) |
| reward RSDR | 0.63 | **0.107** | 214.6 | 135.0 | 4.14 | **11.2** | **−9.5** (−2.7, −9.6, −16.1) | −1.7 (−0.9, −1.8, −2.4) | **−6.2** (−6.0, −6.6, −6.0) |
| (4000–5000 checkpoint 평균) UDR | 0.71 | 0.033 | 228.4 | 137.7 | 4.58 | 18.1 | 0 | 0 | 0 |
| (4000–5000 checkpoint 평균) reward RSDR | 0.66 | **0.125** | 219.2 | 136.4 | 4.28 | **12.3** | −5.3 (−2.1, −10.4, −3.5) | −0.8 (+0.1, −1.3, −1.4) | **−5.2** (−5.4, −5.4, −4.8) |

(2000 iteration UDR 잔차 sd: return 평균 3.3, CVaR10 1.1, drop CVaR10 0.7. 단 긴 UDR 3 seed 사이 편차는 return 평균 ±12로 더 큼.) 마지막 q: ESS 0.65 × 1024, corner 질량 0.24(uniform 0.11).

- **2000 iteration 결과와 방향이 바뀜.** 2000에서는 RSDR이 return ↑(+16) · drop 꼬리 ↑(+2.9)였는데, 5000에서는 return ↓(−5 – −10) · drop 꼬리 ↓(−5 – −6, UDR sd의 7–9배, 3 seed 모두). 이유는 주로 UDR 쪽 변화: 긴 학습에서 UDR은 return이 계속 오르는 대신 drop 꼬리가 14.2 → 18.8로 커짐(낙하가 무거운 칸에 몰림: drop 표 중간 마찰 × 무거운 칸 13.0, 미끄러움 × 중간 질량 11.5). RSDR은 drop 꼬리가 14.9(2000) → 11.2로 줄고 return은 225 → 215로 내려감.
- **E_q 제약이 꼬리 제약처럼 작동**(§10.8 IW 결과와 같은 해석): 제약이 q(무거운 상자 쪽) 위의 평균이라, 정책은 무거운 칸의 낙하를 줄이고 가벼운 칸에서 예산을 씀(drop 표 미끄러움 × 가벼움 0.4 → 4.0, 중간 마찰 × 가벼움 0.1 → 2.3; 무거운 칸 13.0 → 7.2, 8.9 → 4.0). 결과적으로 ξ에 걸쳐 낙하가 고르게 퍼짐.
- **대가**: 성공 0.72 → 0.63. 잃은 곳은 corner가 아니라 높은 마찰 칸(성공 높은 마찰 × 중간 질량 0.85 → 0.59, × 무거움 0.76 → 0.48), 중간 마찰 × 중간 질량(0.90 → 0.74), 가벼운·높은 마찰(0.84 → 0.71). corner(= 미끄러움 × 무거움, 0.03 → 0.11) 말고 나머지 가벼운·미끄러운 칸들(0.93–0.94, 0.73)은 비슷. return CVaR10은 두 방법 모두 135–138 근처(최악 10% ξ는 대부분 실패 episode라 return 하한에 붙음)여서 구별력이 작음.
- 정리: 길게 학습하면 reward RSDR + PPO-Lag는 "return 평균을 내주고 corner 성공과 비용 꼬리를 얻는" 쪽으로 감. 같은 return에서 비용 꼬리가 줄어든 것이 Safe-RSDR의 목표에 더 가까운 결과지만, return 손해(−5 – −10)가 seed 편차 안팎이라 trade-off 곡선이 실제로 이동했는지(지배하는지)는 이 평행 이동만으로 판정하지 않음. 같은 길이 UDR 예산 sweep 결과는 §10.9.2 참조. corner 성공 상승은 3500에서 멈춤.

#### 10.9.1 cost 점수 sampler도 5000 iteration (`runs/safe_pick_cost_long.sh`)
§10.7 gym-f1식 cost 점수 sampler(원래 PPO-Lag, cost_rate 점수, 늦은 시작, β 초기 −1, dual lr 0.05 · clip 0.05)를 scale 1, 6으로 3 seed × 5000. 2000에서는 β가 −1에 고정됐던 것을 길이로 풀 수 있는지 확인.

| 설정 (5000) | 성공 | corner 성공 | return 평균 | return CVaR10 | drop 평균 | drop CVaR10 | return 평균 잔차 | return CVaR10 잔차 | drop CVaR10 잔차 | 성공 잔차 |
|---|---|---|---|---|---|---|---|---|---|---|
| UDR | 0.72 | 0.030 | 231.7 | 137.6 | 4.73 | 18.8 | 0 | 0 | 0 | 0 |
| reward RSDR | 0.63 | **0.107** | 214.6 | 135.0 | 4.14 | 11.2 | −9.5 | −1.7 | **−6.2** | −0.04 |
| cost RSDR scale 1 | 0.68 | 0.025 | 210.0 | 130.7 | 3.13 | 11.6 | −1.1 (−5.0, +7.1, −5.4) | **−4.6** (−5.4, −1.6, −6.7) | −3.6 (−3.2, −3.4, −4.1) | **+0.10** (+.08, +.16, +.08) |
| cost RSDR scale 6 | 0.52 | 0.007 | 183.7 | 122.9 | 2.99 | 9.7 | −25.5 (−9.4, −10.8, −56.2) | −12.2 | −5.2 | −0.04 |

(잔차 정의는 위와 같음: 2000 iteration UDR 예산 sweep 기울기, `lag_udr_long` 통과. 4000–5000 checkpoint 평균도 같은 방향: scale 1 return +0.4, CVaR10 −4.7, drop CVaR10 −3.1, 성공 +0.09.)

- **β는 길이로 풀림, 하지만 느림.** β가 갱신당 최대 0.25%(dual clip 0.05 × lr 0.05)만 움직여 5000에서 scale 1 −1.51 – −1.73, scale 6 −1.16 – −1.65. 2000까지는 −1.05 근처.
- **sampler가 corner가 아니라 가벼운 상자 쪽으로 감.** 학습 중 q의 질량 배율 평균이 scale 1에서 2.2–2.6, scale 6에서 0.5–2.2(uniform 3.25). scale 6 seed 2는 2000부터 질량 0.5 한 점으로 붕괴(ESS 1, 가중치 엔트로피 0)한 채 끝까지 회복 못 함. 최종 ESS 비율 scale 1 0.58, scale 6 0.08. 평가(Sobol)에서는 drop이 무거운 칸에 몰려 있으므로(scale 1 표: 무거움 9.4/3.6/0.5, 가벼움 0.0–0.03) 학습 중 cost_rate 점수와 평가 비용이 어긋남. 원인은 미확인 — 후보: cost_rate = 비용/궤적 길이라 일찍 끝나는 궤적(가벼운 상자가 튕겨 나가는 경우 등)에서 커짐.
- 그래서 **corner 성공은 UDR과 같거나 낮음**(0.025, 0.007). scale 1의 이득은 성공·drop 쪽: drop 평균 3.1(예산 5보다 한참 아래 — E_q 제약이 가벼운 쪽 q에 걸리기 때문), 같은 drop 기준 UDR 직선보다 성공 +0.10, drop 꼬리 −3.6, return 평균은 직선 위(−1.1, seed 편차 안). 대신 return CVaR10 −4.6.
- scale 6은 seed 2 붕괴 때문에 평균이 나쁨(return 잔차 −56). 나머지 두 seed도 return −9 – −11, corner 0.01.
- 정리: cost 점수 sampler는 길게 학습해도 취약 영역(corner)을 찾지 못함. 비용 꼬리를 줄이는 효과는 reward 점수 sampler(−6.2)보다 작음(−3.6). Safe-RSDR의 sampler 점수로는 reward 점수가 낫다는 §10.8 결론 유지.
- scale 6/12의 예산 clip 실험 결과는 §10.10 참조.

#### 10.9.2 같은 학습 길이 UDR 예산 sweep (5000 iteration)

runs/safe_pick_udr_budget_long.sh: PPO-Lag + UDR, drop 학습 예산 2.5/3.5 및 기존 5, 각 3 seed. 평가 예산은 모두 5/1로 고정. 같은 Sobol ξ 1024개 × 평가 seed 8개. 기존 2000 iteration 기울기의 평행 이동 대신 9개 UDR run의 uniform 평균 drop을 x로 직접 OLS 적합하였다. 후반 비교는 4000/4250/4500/4750/5000 checkpoint를 seed 안에서 먼저 평균한 뒤 UDR도 같은 창으로 적합하였다. ±는 학습 seed 간 표준편차이며 checkpoint 수를 학습 seed 수로 세지 않는다.

| 설정 | return 평균 | return CVaR10 | 성공 | corner 성공 | drop 평균 | drop CVaR10 |
|---|---|---|---|---|---|---|
| UDR 5 | 231.7±12.2 | 137.6±3.6 | 0.719±0.054 | 0.030±0.010 | 4.73±0.52 | 18.77±1.91 |
| UDR 3.5 | 212.6±6.1 | 133.8±0.3 | 0.618±0.068 | 0.014±0.011 | 2.68±0.57 | 10.17±1.32 |
| UDR 2.5 | 194.6±13.7 | 131.9±1.7 | 0.493±0.134 | 0.010±0.006 | 1.98±0.88 | 7.97±2.77 |
| reward RSDR | 214.6±3.3 | 135.0±0.3 | 0.629±0.030 | 0.107±0.026 | 4.14±0.65 | 11.23±1.43 |
| cost scale 1 | 210.0±6.1 | 130.7±1.9 | 0.676±0.040 | 0.025±0.002 | 3.13±0.41 | 11.60±0.55 |
| cost scale 6 | 183.7±6.1 | 122.9±8.7 | 0.519±0.092 | 0.007±0.005 | 2.98±1.67 | 9.67±2.96 |

| 지표 | 최종 OLS 기울기 / 절편 | UDR 잔차 sd | 후반 평균 OLS 기울기 / 절편 | UDR 잔차 sd |
|---|---|---|---|---|
| ret | +13.353 / +171.141 | 6.058 | +13.030 / +169.907 | 7.708 |
| rcv | +1.886 / +128.535 | 2.394 | +1.815 / +128.961 | 1.123 |
| succ | +0.089 / +0.330 | 0.055 | +0.087 / +0.338 | 0.053 |
| corner | +0.008 / -0.007 | 0.007 | +0.009 / -0.009 | 0.006 |
| dcv | +3.740 / +0.588 | 0.838 | +3.995 / -0.481 | 0.745 |

UDR 평균 drop 관측 범위: 최종 0.76–5.35, 후반 평균 1.46–4.62. 범위 밖 seed는 외삽.

| 평가 iteration | 설정 | return 잔차 | return CVaR10 잔차 | 성공 잔차 | corner 잔차 | drop CVaR10 잔차 | UDR 범위 안 seed |
|---|---|---|---|---|---|---|---|
| 5000 | reward RSDR | -11.8±5.7 | -1.3±0.9 | -0.071±0.031 | +0.081±0.024 | -4.84±1.06 | 3/3 |
| 5000 | cost scale 1 | -2.9±5.9 | -3.7±2.3 | +0.066±0.036 | +0.008±0.003 | -0.69±0.98 | 3/3 |
| 5000 | cost scale 6 | -27.3±22.5 | -11.3±11.5 | -0.078±0.070 | -0.010±0.018 | -2.08±3.66 | 3/3 |
| 4000–5000 평균 | reward RSDR | -6.4±3.6 | -0.3±0.6 | -0.055±0.016 | +0.095±0.010 | -4.35±0.70 | 3/3 |
| 4000–5000 평균 | cost scale 1 | -0.4±3.3 | -3.6±2.0 | +0.060±0.022 | +0.002±0.002 | +0.04±0.40 | 3/3 |
| 4000–5000 평균 | cost scale 6 | -22.3±20.5 | -12.4±9.2 | -0.048±0.066 | -0.012±0.016 | -1.41±3.34 | 2/3 |

- reward RSDR 5000 잔차(seed 0/1/2): return -4.7 / -12.0 / -18.7, drop CVaR10 -3.35 / -5.63 / -5.56, corner +0.079 / +0.054 / +0.112.

- reward RSDR 후반 평균 잔차(seed 0/1/2): return -3.2 / -11.5 / -4.5, drop CVaR10 -4.84 / -4.85 / -3.36, corner +0.106 / +0.083 / +0.097.

**판정:** 같은 평균 drop 기준 drop 꼬리 감소 방향은 두 집계의 세 seed에서 일관되지만, return 비열등 방향은 일관되지 않는다. 꼬리 비용 개선과 평균 성능의 trade-off이며 전체 곡선 지배로 단정하지 않는다. 표의 잔차 및 UDR 잔차 sd는 기술적 비교이며 신뢰구간이나 유의성 검정이 아니다.

근거: scripts/compare_safe.py --task pick --root runs/safe_pick_main --final-iter 5000 → phase3_safe_pick_long.json; scripts/safe_pick_frontier_resid.py --sweep lag_udr_long lag_udr_b3.5_long lag_udr_b2.5_long --unshifted --sweep-iter 5000 --iters 5000 → phase3_safe_pick_frontier_5000.json; 동일 후반 창(--sweep-iters 및 --iters 4000 4250 4500 4750 5000) → phase3_safe_pick_frontier_late.json. 기존 방식의 anchored 비교도 *_anchored.json에 보존하였다.

### 10.10 cost 점수의 예산 clip (2000 iteration)

runs/safe_pick_clip.sh: scale 6/12, clip 1.0과 동일 길이의 기존 비clip 설정을 각 3 학습 seed로 비교. 정규화된 episode 비용 rate의 log target 입력만 예산에서 자르고 β dual에는 자르지 않은 비용을 사용하였다. 평가 및 잔차는 같은 Sobol ξ 1024개 × 평가 seed 8개, drop/table 평가 예산 5/1이다. ±는 학습 seed 간 표준편차이다.

| 설정 | return 평균 | return CVaR10 | 성공 | corner 성공 | drop 평균 | drop CVaR10 |
|---|---|---|---|---|---|---|
| UDR 5 | 219.7±4.0 | 137.4±1.3 | 0.710±0.026 | 0.038±0.015 | 5.51±0.09 | 14.22±0.56 |
| scale 6 | 177.9±3.3 | 126.4±1.0 | 0.465±0.028 | 0.006±0.002 | 2.56±0.41 | 9.27±1.32 |
| scale 6 + clip | 176.9±1.2 | 126.4±1.2 | 0.491±0.008 | 0.009±0.005 | 2.59±0.34 | 8.79±0.07 |
| scale 12 | 181.3±7.5 | 123.3±0.4 | 0.482±0.061 | 0.003±0.003 | 2.67±0.57 | 9.62±1.50 |
| scale 12 + clip | 174.8±22.7 | 123.8±1.4 | 0.401±0.242 | 0.003±0.002 | 3.85±1.30 | 11.55±2.27 |

§10.5와 같은 2000 iteration UDR 3예산 × 3 seed 실측 OLS 직선(평균 drop 관측 범위 1.67–5.61). 아래 잔차는 같은 uniform 평균 drop에서 비교하며, 범위 밖 seed는 외삽이다.

| 평가 iteration | 설정 | return 잔차 | return CVaR10 잔차 | 성공 잔차 | corner 잔차 | drop CVaR10 잔차 | UDR 범위 안 seed |
|---|---|---|---|---|---|---|---|
| 2000 | scale 6 | -2.3±2.0 | -6.6±0.5 | +0.010±0.017 | -0.003±0.002 | +2.32±0.42 | 3/3 |
| 2000 | scale 6 + clip | -3.6±5.3 | -6.6±0.8 | +0.033±0.024 | +0.000±0.002 | +1.78±0.82 | 3/3 |
| 2000 | scale 12 | -0.2±9.6 | -9.9±1.1 | +0.018±0.073 | -0.007±0.006 | +2.42±0.25 | 3/3 |
| 2000 | scale 12 + clip | -22.0±39.1 | -11.1±0.5 | -0.171±0.360 | -0.016±0.014 | +1.69±0.76 | 2/3 |

| 설정 | sampler 시작 iteration (seed별) | 최종 q grid ESS (seed별) | q corner 질량 | 학습 mass 평균 (마지막 250, seed별) | mass 범위폭 최소 (마지막 250, seed별) | 마지막 weight entropy | 마지막 β | clip 비율 평균 (마지막 250) |
|---|---|---|---|---|---|---|---|---|
| scale 6 | 450 / 475 / 475 | 229.1 / 198.3 / 308.9 | 0.000±0.000 | 1.25 / 1.31 / 2.21 | 2.866 / 3.344 / 3.035 | 2.026 / 0.000 / 0.000 | -1.029 / -1.024 / -0.984 | – / – / – |
| scale 6 + clip | 400 / 1788 / 463 | 327.2 / 380.5 / 419.8 | 0.005±0.003 | 1.61 / 2.68 / 1.62 | 4.264 / 2.265 / 5.446 | 0.000 / 1.909 / 2.838 | -1.146 / -0.961 / -1.001 | 0.439 / 0.181 / 0.411 |
| scale 12 | 325 / 438 / 338 | 220.5 / 136.4 / 1.0 | 0.001±0.001 | 1.56 / 1.51 / 0.74 | 1.663 / 2.075 / 0.000 | 0.635 / 0.006 / 0.000 | -1.072 / -1.026 / -1.073 | – / – / – |
| scale 12 + clip | 413 / 600 / 413 | 243.4 / 249.7 / 3.1 | 0.001±0.001 | 1.39 / 1.21 / 3.99 | 3.564 / 4.250 / 0.020 | 2.594 / 2.809 / 0.031 | -1.123 / -1.048 / -1.086 | 0.409 / 0.422 / 0.219 |

- **붕괴 확인:** q grid ESS ≤ 2인 checkpoint가 한 번이라도 있었던 seed 수와, 마지막 250 iteration 중 90% 이상에서 실제 학습 mass 범위폭 ≤ 0.01인 seed 수를 구분하였다. weight entropy 0은 GMM 성분 하나를 뜻할 뿐 물성 한 점의 증거는 아니며, 좁은 q는 고정 Sobol grid가 제대로 포착하지 못할 수 있다.
- **scale 6:** grid 집중 0/3 → 0/3, 좁은 학습 mass 0/3 → 0/3. clip에서는 위 두 기준의 집중이 관측되지 않았다(관측 checkpoint 및 마지막 학습 구간에 한함). q corner 질량 0.000 → 0.005 (uniform 0.110). 평균상 여전히 uniform 이하의 corner 질량이다. clip 후 corner 성공 변화 +0.003 (seed별 -0.003 / +0.012 / +0.001), drop CVaR10 잔차 변화 -0.54 (seed별 -0.49 / -1.44 / +0.31). 두 정책 지표의 동시 개선은 세 seed에서 일관되지 않는다.
- **scale 12:** grid 집중 1/3 → 0/3, 좁은 학습 mass 0/3 → 0/3. clip에서는 위 두 기준의 집중이 관측되지 않았다(관측 checkpoint 및 마지막 학습 구간에 한함). q corner 질량 0.001 → 0.001 (uniform 0.110). 평균상 여전히 uniform 이하의 corner 질량이다. clip 후 corner 성공 변화 +0.001 (seed별 -0.001 / +0.003 / +0.000), drop CVaR10 잔차 변화 -0.73 (seed별 +0.38 / -0.57 / -2.02). 두 정책 지표의 동시 개선은 세 seed에서 일관되지 않는다.
- 해석: ESS 회복 자체와 어려운 ξ에서의 정책 개선은 별개이다. corner 질량의 uniform 대비 크기와 corner 성공·drop 꼬리 잔차를 함께 보아야 하며, 3 seed 및 선형근사 범위 밖 비교로 우월성을 단정하지 않는다.
근거: scripts/compare_safe.py --task pick --root runs/safe_pick_main --final-iter 2000, scripts/safe_pick_clip_diagnostics.py, scripts/safe_pick_frontier_resid.py --iters 2000 --sweep-iter 2000 --unshifted → phase3_safe_pick_clip.json, phase3_safe_pick_clip_diagnostics.json, phase3_safe_pick_clip_frontier.json (anchored 대조: phase3_safe_pick_clip_frontier_anchored.json).

## 9. 남은 일
- **ξ가 비용을 좌우하는 태스크**(Safe-RSDR 판정에 필요). 학습 전에 기존 정책으로 split-half 신뢰도와 ξ–비용 상관을 먼저 재서(수 분) 통과한 설계만 본 실험. 후보:
  1. **SafePickCube**(추천): Phase 2에서 이미 ξ(상자 질량 × 마찰)가 결과를 크게 좌우함이 확인됨(UDR 최악 영역 성공률 0.25). 비용 = 상자 낙하·미끄러짐, 테이블 접촉력·그립력 초과(libfranka reflex보다 낮은 임계값). 무거운·미끄러운 상자에서 같은 정책이 더 세게 쥐거나 떨어뜨리므로 비용이 ξ를 따라갈 가능성이 큼.
  2. SafeReach에 토크 기반 비용(관절 토크가 한계의 x% 초과): payload가 중력 토크를 직접 바꿈. 단 정책이 토크를 관측하지 않아 학습이 어렵고, 기존 keep-out과 겹침.
- ξ별 최악 제약(exact-penalty dual) 옵션: ξ별 비용이 재현되는 태스크에서만 의미가 있음.
- λ_keepout이 1000 iteration 끝에도 증가 중: 더 긴 학습에서 비용이 예산 아래로 내려가는지는 확인하지 않음.
