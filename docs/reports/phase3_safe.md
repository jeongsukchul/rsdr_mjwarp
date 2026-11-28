# Phase 3 보고 — Safe-RSDR (작성 중, 2026-11-28)

상태: 구현·테스트 완료, SafeReach pilot(UDR × PPO-Lagrangian / CaT / 무제약 PPO) 학습 중.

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
- λ는 ξ 전체에 하나라서 제약은 ξ에 대한 평균으로만 만족됨(작업지시 7.3). ξ별 최악을 직접 제약하는 exact-penalty dual(SCARED식)은 아직 구현하지 않음.

## 5. 평가 (`src/rsdr_mjwarp/evaluation/evaluator.py`)
비용 event term이 있으면 episode별 비용 합 C[seed, ξ, k]를 모음(dt 안 곱함). 보상과 같은 집계를 최악이 큰 쪽으로: ξ별 seed 평균 → ξ에 대한 평균 / CVaR10(상위 10%) / 최대. 추가로 위반율(비용 > 0인 episode 비율)과 예산 초과율(`eval_cost_limits`), 각각 평균과 상위 10% ξ. `eval_*.npz`에 `costs`, `cost_names` 저장.

## 6. 태스크: `Rsdr-FR3-SafeReach` (`src/rsdr_mjwarp/tasks/fr3_safe.py`, 작업지시 7.4)
- `Rsdr-FR3-Reach`(보상·관측·action 그대로)에 비용 두 개:
  - **keep-out**: 보이지 않는 기둥(관측에 없음, 충돌체 없음) x [0.45, 0.55], y [−0.04, 0.04], z [0, 0.30] (robot base 기준). grasp site, hand, 손가락 둘, link7 중 하나라도 상자에서 3 cm 안이면 1. 목표는 상자에서 8 cm 밖에서만 뽑음 → 모든 목표는 위반 없이 도달 가능하지만, 기둥 양쪽을 낮게 오가려면 위나 옆으로 돌아가야 함. home 자세는 상자에서 11 cm.
  - **관절 한계**: 팔 관절이 범위의 가운데 90% 밖이면 1(하드 한계 안쪽의 소프트 한계).
- **ξ (2차원, 이 태스크용)**: 손에 더한 payload 0–3 kg(slow, set_const; FR3 정격 payload 3 kg), 팔 위치 제어 kp × 0.3–1.0(fast, kv는 그대로). 측정(MuJoCo C, 1초에 걸쳐 목표 관절각 이동): kp × 0.5면 이동 중 손이 명목 궤적에서 최대 4 cm, × 0.3이면 9 cm 벗어남; payload 3 kg은 정지 처짐 0.5–2 cm 추가. 즉 같은 정책의 위반 위험이 ξ에 따라 크게 달라짐. Phase 2의 Reach DR(damping·kp ±10%)은 궤적을 mm 단위로만 바꿔 안전 비교에 의미가 없어 범위를 넓힘.
- 예산: keep-out 5, 관절 한계 5 (500 step episode당 위반 step 수, 1%).
- 실기 FR3 한계(libfranka reflex)와의 관계: 이 태스크의 비용은 기하·관절 위치 기준이라 힘 임계값이 없음. 힘 기반 비용(그립력, 테이블 접촉력)은 SafePickCube에서 다룰 항목(§9).

## 7. 테스트
- `tests/unit/test_safe.py`: GAE가 RSL-RL과 같음(hard done), soft 연속 계수, 비용 집계의 최악 방향.
- `tests/gpu/test_safe_reach.py`: payload·kp readback, payload만 set_const 유발(kp는 fast), `extras["cost"]` 형태·이름, home 자세에서 비용 0, 점–상자 거리.
- 기존 unit + FR3 GPU 테스트 62개 통과(adapter에 `kind` 도입 후 회귀 없음).
- 학습 smoke(1024 env, 25–45 iteration): PPO-Lagrangian / CaT / 무제약 PPO / RSDR(lagrangian·cost score) 모두 끝까지 돌고 평가에 비용 지표가 나옴.

## 8. 결과
(학습 후 작성)

## 9. 남은 일
- SafePickCube(그립력·테이블 접촉력·상자 낙하 비용; 질량 DR과 그립력 제약이 얽히는 설정).
- ξ별 최악 제약(exact-penalty dual) 옵션.
