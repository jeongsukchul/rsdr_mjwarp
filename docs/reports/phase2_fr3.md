# Phase 2 보고 — FR3 + Franka Hand (2026-11-28)

상태: 본 실험 완료. JAX 원본 PandaPickCube 정의(§2.0) + Brax식 tanh-Gaussian 정책으로 NoDR / UDR / RSDR × 3 seed, 각 197M step(§7). RSDR이 return CVaR10 177 vs UDR 148, 성공률 CVaR10 0.67 vs 0.22로 꼬리 성능을 개선하고 평균은 같음. 벤치마크 A–E 측정 완료(§8). jax_compat(set_const 없음)는 무거운 상자에서 시뮬레이션이 발산해 FR3에서 쓸 수 없음 → consistent 필수(§9).

## 1. 모델 (`src/rsdr_mjwarp/assets/fr3_hand.py`)
- FR3 v1: Menagerie `franka_fr3/fr3.xml`(commit 14ceccf). 이 기기에 FR3 v2 MJCF가 없어 v1 사용. 실제 보유 기기가 v2라면 같은 코드로 MJCF 경로만 바꾸면 됨.
- Franka Hand: `franka_emika_panda/hand.xml`을 MjSpec으로 FR3 flange site에 붙임. 실제 장착과 같이 z축 −45°(Menagerie panda.xml의 hand 자세와 같음). Menagerie 파일은 복사·수정하지 않고 메모리에서만 바꿈(`RSDR_MENAGERIE_DIR`).
- 충돌: JAX PandaPickCube가 쓰는 Menagerie MJX Panda와 같은 설계.
  | geom | 충돌 |
  |---|---|
  | 팔 link mesh, hand mesh, finger mesh | 없음 |
  | hand capsule (primitive) | 바닥과만 |
  | 손가락 pad box 5개씩 (`left_pad1..5`, `right_pad1..5`) | 바닥·큐브와. priority 1 → 접촉 마찰 = pad 마찰 |
  - priority가 같으면 MuJoCo는 두 geom 마찰의 최댓값을 써서 pad 마찰 DR이 큐브 마찰(1.0)에 가려짐. priority로 pad 값이 쓰이게 함.
- 그리퍼: hand.xml은 tendon에 0–255 ctrl의 general actuator. mjlab의 joint-position action이 joint actuator만 다루므로 `finger_joint1`의 position actuator로 바꾸고(kp 350, kv 10, ±200 N, 0–0.04 m, finger damping 10 — MJX Panda 값), 다른 손가락은 hand.xml의 equality로 따라옴.
- 팔: fr3.xml의 position actuator 그대로(kp 4500/3500/2000, kv 450/350/200), mjlab `XmlActuatorCfg`로 감쌈.

## 2. 태스크 (`src/rsdr_mjwarp/tasks/fr3.py`)
### 2.0 `Rsdr-FR3-PickCube` = JAX 원본 PandaPickCube 정의 (본 실험)
장면·큐브·lifting command·성공 지표는 아래 2.1의 mjlab cfg를 그대로 쓰고, 행동·보상·종료·관측을 원본(`custom_envs/manipulation/franka_emika_panda/pick.py`)과 같게 함.
| 항목 | 원본 PandaPickCube | FR3 |
|---|---|---|
| 행동 | `ctrl ← clip(ctrl + 0.04 a)` (적분형) | 같음: 팔 7 + 손가락 1 관절 목표를 policy step마다 0.04 a씩 누적, 관절 범위로 clip, reset 때 home으로 |
| 보상 (가중치) | gripper_box 0.4, box_target 0.8 (손이 큐브 1.2 cm 안에 한 번 들어간 뒤부터), no_floor_collision 0.025, robot_target_qpos 0.03 | 같음. 각 항 식도 같음 (`1 − tanh(5·거리)` 등) |
| episode | 300 step (6 s), 큐브가 \|pos\| > 1 또는 z < 0이면 종료 | 같음 |
| 관측 추가 | ctrl − qpos, 큐브 회전 | 같음 (mjlab 관측에 추가) |
| 큐브 | 4 × 4 × 6 cm, 0.096 kg, 방향 고정 | 4 cm 정육면체, 0.1 kg, 방향 고정 |
| sampler 점수 | step 평균 보상 × 1 (`reward_scale_for_sampler` 기본값) | 같음 (step당 최대 1.255) |
| PPO | Brax: 1024 env × 10 step, 8 epoch × 32 minibatch, γ 0.97, 200M step | RSL-RL: 4096 env × 24 step, 8 epoch × 32 minibatch, γ 0.97, 2000 iteration = 197M step |
- PPO epoch·minibatch는 mjlab 기본값(5 × 4)으로는 학습되지 않아 바꿈(§6).

### 2.1 `Rsdr-FR3-PickCube-MjlabReward` (첫 정의, 기록용)
- `Rsdr-FR3-PickCube`: mjlab `make_lift_cube_env_cfg`(Yam lift-cube의 공통 cfg) + FR3 entity. Yam cfg에서 바꾼 것:
  | 항목 | Yam | FR3 |
  |---|---|---|
  | 큐브 | 4 cm, 0.05 kg | 4 cm, 0.1 kg (원본 box 0.096 kg) |
  | 큐브 위치 x / y / yaw | 0.2–0.4 / ±0.2 / ±180° | 0.45–0.65 / ±0.15 / 0 (원본처럼 고정) |
  | 목표 x / y / z | 0.3–0.5 / ±0.2 / 0.2–0.4 | 0.45–0.65 / ±0.15 / 0.2–0.4 |
  | 목표 재샘플 | 8–12 s | episode당 1회(reset 때만) |
  | episode | 20 s | 10 s (500 policy step) |
  | 손끝 마찰 startup DR | 있음 | 제거(RSDR ξ로 대체) |
  | ee–바닥 접촉 종료 | 있음 | 없음(기본). `terminate_on_ground_contact=True`로 복원 가능 |
  | action scale | 0.25·effort/kp | 팔 0.5 rad, 그리퍼 0.04 m |
  - 종료를 time-out만 두는 이유: 모든 env가 같이 reset되어 큐브 질량 갱신(set_const ALL)이 episode 경계마다 한 번만 돈다(작업 지시서 6.3의 "reset 동기화" 전략). 비동기 reset의 비용은 벤치마크 C에서 측정.
- `Rsdr-FR3-Reach`: 같은 장면에서 큐브 없이 grasp site가 목표 위치를 따라감(목표 4–6 s마다 재샘플). DR은 damping·kp만. 확인 실행(NoDR, 300 iteration): 평가 return mean 932 / CVaR10 911 (최대 1,000) — 150 iteration에 수렴.

## 3. DR adapter (`src/rsdr_mjwarp/attach/adapters/fr3.py`)
ξ 4차원, 범위는 JAX PandaPickCube `dr_range`, 그룹당 스칼라 1개:
| 그룹 | 범위 | 적용 | 종류 |
|---|---|---|---|
| cube_mass_scale | 0.5–6 | 큐브 질량과 inertia × s | slow (set_const 필요) |
| pad_friction | 0.5–1.25 | 양쪽 손가락 pad 10개의 미끄럼 마찰 | fast |
| joint_damping_scale | 0.9–1.1 | 팔 7 + 손가락 2 관절 damping × s | fast |
| actuator_kp_scale | 0.9–1.1 | 팔 position actuator kp × s (bias도) | fast |
- 선택 그룹 `link_mass_scale/<body>`(0.9–1.1, slow): 원본의 링크 질량 DR.
- 모든 인덱스는 mjlab entity에서 이름으로 찾아 캐시. 원본 버그 2개(링크 질량이 한 body씩 밀림, 왼쪽 pad 마찰 미적용)는 구조적으로 생기지 않고 테스트로 확인(§5).
- 원본과 다른 점(의도): 큐브 inertia를 질량과 같은 배율로 바꿈(균일 밀도 변화. 원본은 질량만). 배율은 항상 compile 값 기준.
- set_const: ξ의 slow 차원이 실제로 바뀐 경우에만 실행(`RsdrEnvState.apply_now`). 마찰·damping·gain만 바뀌면 재계산 없음.
- critic: ξ를 domain 기준 [−1, 1]로 정규화해 privileged 관측으로 추가. actor 관측은 mjlab lift-cube 그대로(관절 위치·속도, ee→큐브, 큐브→목표, 직전 action).

## 4. sampler·평가
- 점수 J = episode 평균 max(raw reward, 0) × scale. 본 실험(§2.0)은 원본과 같이 scale 1(step당 최대 1.255). mjlab 보상 정의(§2.1)는 step당 최대 3이라 1/3.
- per-episode ξ, 4096 episode마다 GMMVI update(episode 300 step이므로 약 12.5 iteration마다). reset이 동기화되어 있으면 각 episode는 직전 update 전에 queue된 ξ로 시작하므로, 현재 sampler 상태의 episode만 쓰면 episode 묶음 3개 중 2개를 버리게 됨(smoke 실행에서 확인: update가 1,500 step마다). 해결:
  - 한 단계 전 sampler 상태에서 뽑힌 episode도 사용(`per_episode_max_lag=1`). 그 상태의 GMM(means, chols)을 보관해 importance weight의 background density를 정확히 계산(원 GMMVI의 sample DB 재사용과 같은 구조).
  - update 뒤에는 아직 적용 전인 queue의 ξ를 새 sampler에서 다시 뽑음.
  - toy target에서 lag 0 / 1 / 2의 최종 TV(seed 3개): cartpole 형태 β=−10 0.006–0.031 / 0.007–0.015 / 0.007–0.010, cos2d β=−10 0.014–0.029 / 0.014–0.030 / 0.014–0.029 → 차이 없음(`tests/unit/test_gmmvi_lagged_samples.py`).
- 평가: 4차원이라 64×64 격자 대신 scrambled Sobol 1024점(seed 0 고정) × 평가 seed 4. ξ별 seed 평균 → mean / CVaR10 / min. 성공률 = episode 중 큐브가 목표 5 cm 안에 한 번이라도 들어감(lifting command의 `at_goal`), 같은 방식으로 ξ별 평균 → mean / CVaR10.

## 5. 테스트 (`tests/gpu/test_fr3_adapter.py`, 전부 통과)
| 작업 지시서 6.4 | 테스트 |
|---|---|
| world 0만 바꿔도 world 1 유지, dynamics가 달라짐 | world 0에만 ξ 적용 → 질량은 world 0만 바뀜. 같은 action 40 step 뒤 world 1 = world 2(nominal), world 0만 다름 |
| reset 후 ξ 보존, readback = 적용값 | pending ξ가 reset 시 적용되고 다른 env는 그대로. time-out auto-reset 뒤에도 유지. 무작위 ξ readback 일치(1e-6) |
| 양쪽 손가락 마찰 | pad 10개 모두 값이 바뀌고, 다른 geom과 torsional·rolling 마찰은 그대로 |
| 링크 질량이 올바른 body에 | 링크마다 다른 배율 → mj_model 이름 조회로 각 body 질량 = 기본값 × 자기 배율. hand 0.73 kg, link1 2.93 kg 확인(원본 버그에서는 0.015, 0.65) |
| set_const 정확성 | 마찰·damping·kp만 바꾸면 set_const 0회, 큐브 질량을 바꾸면 1회. 결과 `body_subtreemass`, `dof_invweight0`가 MuJoCo C `mj_setConst`와 일치. jax_compat는 0회 |
| 평가 성공률 | 목표를 큐브 위치에 두면 1, 멀리 두면 0 |
| mjlab CLI | `train`의 tyro가 cfg 안 객체를 생성자 기본값으로 다시 만듦 → Reach adapter를 하위 클래스로 둠. 세 태스크 모두 CLI를 거친 뒤 adapter가 맞는지 확인 |
- 단위·GPU 테스트 전체: 67개 통과(slow 제외, 9개). lag 수렴 테스트(slow 2개)도 통과.

## 6. 학습이 안 되던 원인과 수정 (2026-11-27)
1. **mjlab lift-cube 보상, 큐브 yaw ±180°** (`runs/fr3`, 3000 iteration): NoDR·UDR 모두 성공률 0, 큐브 높이 0.0236 m(바닥). return 620은 손을 큐브 근처에 두는 보상뿐. 이 실행들은 중단.
2. **물리 확인** (`scripts/check_fr3_grasp.py`, IK로 큐브 위 → 하강 → 닫기 → 들기): 손을 큐브 yaw에 맞추면 8개 world 모두 0.26 m까지 듦 → 물리는 정상. 손 방향을 고정하면 면이 손가락과 맞은 큐브만 집힘. 원본은 큐브 방향이 고정이므로 yaw를 0으로 고정.
3. **yaw 0 + mjlab 보상** (330 iteration): 여전히 손만 큐브에 감(성공률 0). 원본 태스크 정의로 교체(§2.0).
4. **원본 정의 + mjlab PPO(5 epoch × 4 minibatch)** (1000 iteration = 98M step): return 148, 성공률 0, 큐브 높이 0.020 → 손만 큐브에 감. 원본 JAX 결과(PandaPickCubeOrientation, 205M step)는 return 200–216이고 영상에서 큐브를 듦.
5. **PPO update 강도**: Brax는 sample 10k당 gradient step 256회, RSL-RL 기본은 98k당 20회(약 100배 적음). 같은 NoDR seed 0, 250 iteration에서:
   | PPO | return mean | 성공률 | 큐브 높이 (학습 중) | action std |
   |---|---:|---:|---:|---:|
   | 5 epoch × 4 minibatch | 148 | 0 | 0.020 | 0.37 |
   | 8 × 32 | 162 | 0.14 | 0.12 | 0.57 |
   | 8 × 32, entropy 0.02 | 146 | 0 | 0.029 | 3.30 (발산) |
   → 8 × 32를 기본으로 함. iteration당 learning time은 0.33 s → 약 2.5 s(GPU 공유 상태 측정)로 늘어남.
6. **재현 안 됨**: 같은 설정의 본 실행(NoDR·UDR seed 0, 2000 iteration 예정)은 500 iteration까지 성공률 0, 큐브 높이 0.02. 5의 성공은 우연(학습이 비결정적이라 같은 seed라도 다름). 중단.
7. **원본과 남은 차이 두 가지를 맞춤**: (a) 상자: 원본은 4 × 4 × 6 cm(중심 높이 3 cm, 0.096 kg, 마찰 (1, 0.03, 0.003)). 4 cm 정육면체는 손가락 끝을 바닥 가까이 내려야 함. 상자와 위치 범위(x 0.3–0.7, y ±0.2, 목표 z 0.23–0.43)를 원본대로. (b) 관측 noise: mjlab은 actor 관측에 noise(큐브 위치 ±1 cm, 관절 속도 ±1.5 rad/s)를 넣지만 원본은 없음. box_target은 손이 상자 1.2 cm 안에 들어가야 켜지므로 ±1 cm noise가 방해. noise 끔.
   NoDR, 400 iteration, seed 2개:
   | 정책 분포 | seed 0 | seed 1 |
   |---|---|---|
   | Gaussian | 250: 성공률 0.11, 400: 0.59 (학습 중 상자 높이 0.03 → 0.18) | 0 (높이 0.029 유지) |
   | Beta | 0 | 0 |
   → Gaussian으로 본 실험(`runs/fr3_box`, 2000 iteration). 잡기 발견이 여전히 seed에 따라 갈림(1/2). 방법 간 비교에서 이 우연이 섞일 수 있으므로 결과에 실행별로 발견 여부를 함께 적음.

8. **본 실행 다시 실패** (`runs/fr3_box`, 상자 + noise 끔 + 적분형 그리퍼, Gaussian): NoDR·UDR·RSDR seed 0 모두 750 iteration까지 성공률 0. 중단.
9. **정책 관찰** (`scripts/inspect_fr3_policy.py`, nominal ξ, env 512개):
   | | 실패 정책 (본 실행 NoDR s0, 750) | 성공 정책 (7의 Gaussian s0, 399) |
   |---|---|---|
   | grasp site–상자 거리 | 0.3 mm (중심에 정확히) | 2–20 mm |
   | 그리퍼 action(raw) | +0.6 ~ +0.9 | −5 ~ −7 |
   | 그리퍼 목표 | 0.04 (최대 열림에서 clip) | 0 (닫힘) |
   | 상자 최대 높이 | 0.03 (바닥) | 0.36 |
   적분형 그리퍼는 목표가 최대 열림에서 clip되므로, 정책 평균이 양수가 되면 탐색 noise로는 닫히지 않음.
10. **그리퍼를 절대 명령으로** (0.02 + 0.02 a): NoDR seed 3개 모두 400 iteration 성공률 0. 정책은 그리퍼를 70% 연 채(손가락 0.03) 상자 중심에 머묾. 잡기는 "닫기 + 들기"를 동시에 해야 보상이 생겨 독립적인 매 step 탐색으로는 거의 안 나옴.
11. **탐색 보조 두 가지** (NoDR seed 2개, 400 iteration, 모두 성공률 0):
    - 적분형 그리퍼 + action ±1 clip + entropy 0.01: action std 1.3–1.6으로 커지고 return 감소.
    - 절대 그리퍼 + 양쪽 손가락이 상자에 닿으면 보상 0.25(ManiSkill식, 원본에 없음): 닿기는 학습(0.20–0.23/step)하나 들지 않음. 그리퍼를 닫으라고 명령하는데 손가락이 0.03에서 멈추고 손이 바닥에 92% 닿아 있음. home 자세에서 손이 7.4° 기울어 한쪽 손가락이 1.2 cm 낮아 바닥에 걸리고, 상자 모서리를 대각선으로 집음. 원본 Panda도 같은 home 자세에서 같은 기울기(확인함)라 이것만으로 원본과의 차이는 설명되지 않음.
12. **Brax와 같은 tanh-Gaussian 정책** (`src/rsdr_mjwarp/rl/distributions.py`, RSL-RL 수정 없이 import 경로로 지정): std = softplus + 0.001(초기 0.694), log-prob에 tanh Jacobian, entropy에 Brax의 tanh 보정. 첫 버전은 tanh 뒤 값을 저장해 float32에서 ±1로 포화되면 atanh로 복원이 안 되어 PPO 비율이 넘치고 std가 NaN이 됨(4개 모두 96–368 iteration에서 중단). tanh 전 값을 저장하고 tanh는 action term에서 적용하도록 고침(Brax와 같은 구조). 적분형 그리퍼, NoDR seed 2개, 400 iteration: entropy 0.02 / 0.005 모두 성공률 ≤ 0.001. entropy 0.02 seed 0만 마지막에 학습 중 상자 높이 0.066으로 오르기 시작.
13. **원본 길이에서 학습됨** (`runs/fr3_tanh_long`, tanh-Gaussian, 적분형 그리퍼, entropy 0.02, NoDR seed 3개, 2026-11-28 01:22 시작): 400 iteration까지는 12와 같이 거의 0이었으나 500 iteration부터 세 seed 모두 들기 시작. 평가(ξ 1024개 × episode 4개, 전체 ξ 범위) 성공률:
    | iteration | seed 0 | seed 1 | seed 2 |
    |---:|---:|---:|---:|
    | 250 | 0.017 | 0 | 0 |
    | 500 | 0.736 | 0.566 | 0.422 |
    | 750 | 0.758 | 0.576 | 0.614 |
    | 1000 | 0.727 | 0.667 | 0.634 |
    12의 실패는 길이 부족(400 iteration)이었음. 이 설정을 본 실험 설정으로 확정.

### 6.0 선택지 (불필요해짐)
13이 세 seed 모두에서 학습되어 원본 태스크를 바꾸는 선택지(초기 상태 분포, home 자세, 잡기 보상, 질량 범위 축소)는 쓰지 않음.

### 6.1 ξ 범위 중 물리적으로 불가능한 영역
같은 스크립트로 손을 큐브에 맞춰 집어 올린 결과(world 4개, 나머지 ξ는 nominal):
| 큐브 질량 배율 | pad 마찰 | 들림 |
|---|---|---|
| ≤ 2 | 1.0 | 4/4 |
| 2 | 0.5 | 3/4 |
| 3 | 1.0 / 1.25 | 3/4 / 4/4 |
| ≥ 3 | 0.5 | 0/4 |
| 4 | 0.75 | 0/4 |
| 6 | 0.75 / 1.0 / 1.25 | 0/4 |
그리퍼 조임 힘은 약 7 N(gain 350 × 2 cm). 원본 MJX Panda 그리퍼도 gain 350으로 같아서 원본 범위(질량 0.5–6배)에도 같은 불가능 영역이 있음. 원본과 같은 범위를 유지하고, 결과에서 이 영역을 따로 표시함.

## 7. 결과 (학습 끝난 뒤 작성)
본 실험: `Rsdr-FR3-PickCube-IntGrip-Tanh`, entropy 0.02, 2000 iteration, NoDR / UDR / RSDR × seed 0–2, 모두 `runs/fr3_tanh_long`. NoDR은 13의 실행, UDR·RSDR은 `runs/fr3_main.sh`로 NoDR이 끝난 뒤 시작.

### 7.1 최종 (2000 iteration = 197M step, `scripts/compare_fr3.py --root runs/fr3_tanh_long --final-iter 2000`)
평가: Sobol ξ 1024개 × 평가 seed 4개, ξ별 seed 평균 → ξ에 대해 mean / CVaR10 / min. 표는 학습 seed 3개의 평균 ± 표준편차. 최악 영역 = UDR return(학습 seed 평균) 하위 10% ξ.
| | return mean | return CVaR10 | return min | 성공률 mean | 성공률 CVaR10 | 최악 영역 return | 최악 영역 성공률 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NoDR | 209.6 ± 5.0 | 112.9 ± 1.7 | 104.0 ± 0.1 | 0.628 ± 0.003 | 0 | 119.2 ± 2.1 | 0.007 ± 0.005 |
| UDR | 275.6 ± 0.2 | 148.4 ± 1.9 | 126.8 ± 2.4 | 0.921 ± 0.009 | 0.222 ± 0.076 | 148.5 ± 1.8 | 0.247 ± 0.083 |
| RSDR (β = −10) | 273.0 ± 7.6 | **177.1 ± 12.1** | **132.4 ± 3.2** | **0.960 ± 0.033** | **0.673 ± 0.210** | **178.4 ± 11.8** | **0.754 ± 0.186** |

학습 seed별 (return mean / CVaR10 / 성공률 CVaR10):
| seed | NoDR | UDR | RSDR |
|---|---|---|---|
| 0 | 209.9 / 113.7 / 0 | 275.5 / 150.6 / 0.31 | 272.7 / 180.1 / 0.74 |
| 1 | 214.5 / 114.0 / 0 | 275.5 / 147.1 / 0.17 | 265.6 / 163.8 / 0.44 |
| 2 | 204.5 / 111.0 / 0 | 275.9 / 147.7 / 0.19 | 280.8 / 187.5 / 0.84 |

- RSDR의 return CVaR10은 세 seed 모두 UDR의 가장 좋은 seed보다 높음(163.8–187.5 vs 147.1–150.6). 평균 return은 UDR과 차이가 seed 간 편차 안(273.0 vs 275.6).
- RSDR sampler가 최악 영역(ξ의 10%)에 둔 확률 질량: 0.617 ± 0.009(균등 분포라면 0.10).
- 대가: 가벼운 상자(질량 < 1.5배)에서 return이 UDR보다 15–20 낮음(그림 `phase2_fr3.png` 2열). 성공률은 그 영역에서도 0.96–0.99.
- 학습 곡선: UDR·RSDR은 NoDR보다 들기 시작이 늦음(NoDR 500, UDR 500–1000, RSDR 750–1000 iteration). NoDR 성공률은 1000 iteration 근처 최고(0.63–0.76) 후 약간 감소.
- 관절 damping·kp(±10%)는 세 방법 모두 거의 영향 없음.

성공률, 질량 × pad 마찰 4 × 4 구간 (학습 seed 평균, 행 질량 0.50–1.88 / –3.25 / –4.62 / –6.00, 열 마찰 0.50–0.69 / –0.87 / –1.06 / –1.25):
| 질량 구간 | NoDR | UDR | RSDR |
|---|---|---|---|
| 0.50–1.88 | 0.99 1.00 1.00 0.99 | 1.00 1.00 1.00 0.99 | 0.99 0.99 0.98 0.96 |
| 1.88–3.25 | 0.65 0.92 0.97 0.98 | 1.00 1.00 1.00 0.99 | 0.99 0.99 0.99 0.98 |
| 3.25–4.62 | 0.11 0.34 0.63 0.88 | 0.87 1.00 1.00 1.00 | 0.96 0.99 0.99 0.98 |
| 4.62–6.00 | 0.00 0.04 0.12 0.44 | 0.12 0.79 1.00 0.99 | **0.64** 0.96 0.98 0.99 |
6.1에서 scripted grasp로 "불가능"이라 한 구석(질량 ≥ 3배·마찰 0.5)도 RSDR은 0.64 성공 → 6.1은 단순 수직 잡기의 한계였고 ξ 범위 자체에 불가능 영역은 거의 없음.

### 7.0 중간 기록: NoDR 1000 iteration의 ξ별 성공률 (seed 평균)
| 질량 배율 \ pad 마찰 | 0.50–0.69 | 0.69–0.87 | 0.87–1.06 | 1.06–1.25 |
|---|---:|---:|---:|---:|
| 0.50–1.88 | 0.98 | 0.98 | 0.99 | 0.98 |
| 1.88–3.25 | 0.78 | 0.94 | 0.96 | 0.98 |
| 3.25–4.62 | 0.15 | 0.48 | 0.75 | 0.92 |
| 4.62–6.00 | 0.01 | 0.06 | 0.25 | 0.61 |
관절 damping·kp(±10%)에 따른 차이는 0.66–0.70으로 작음. 실패는 무겁고 미끄러운 구석에 몰림(6.1의 불가능 영역과 겹치나, 6.1의 scripted grasp가 못 든 질량 4–6배·마찰 ≥ 1.06에서도 정책은 0.61 성공 → 6.1은 단순 수직 잡기 기준이라 실제 한계보다 보수적).

## 8. 벤치마크 매트릭스 A–E (`scripts/bench_fr3.py`, 결과 `bench_fr3.json`)
RTX 3090 한 장, 다른 프로세스·MPS 없이 단독 측정(2026-11-28). 태스크는 본 실험 env(`fr3_pick_cube_ref_env_cfg`, 적분형 그리퍼 + tanh). policy step = physics 4 step + manager(관측·보상·종료·reset). 정책 네트워크와 PPO update는 포함하지 않음.

**A. DR 없음**
| worlds | physics step (ms) | physics steps/s | policy step (ms) | policy steps/s | GPU 메모리 (MB) |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.50 | 0.51 M | 7.73 | 33 k | 1103 |
| 1024 | 0.62 | 1.64 M | 8.33 | 123 k | 1429 |
| 4096 | 1.16 | 3.53 M | 11.14 | 368 k | 2749 |
policy step 시간 대부분은 manager(Python·torch) 몫: 4096 world에서 physics 4 step이 4.6 ms, 나머지 6.5 ms.

**B. 빠른 DR (pad 마찰, damping, kp)**: 전체 world에 한 번 쓰기 0.67–0.68 ms(world 수와 무관). 매 step 새 ξ를 쓰면 policy step 7.79 → 8.62 ms(256), 8.33 → 9.25(1024), 11.14 → 12.42(4096), 즉 +0.8–1.3 ms.

**C. 느린 DR (상자 질량) + set_const**: set_const 한 번(전체 world) 13.7–13.9 ms, world 수와 무관. policy step (ms), episode 길이 L:
| worlds | 모드 | 동기 reset L=50 | 비동기 L=50 | 동기 L=500 | 비동기 L=500 |
|---:|---|---:|---:|---:|---:|
| 256 | consistent | 8.29 | 26.09 | 8.00 | 15.67 |
| 256 | jax_compat | 8.49 | 12.47 | 7.95 | 9.70 |
| 1024 | consistent | 8.78 | 27.17 | 8.37 | 24.74 |
| 1024 | jax_compat | 11.77 | 13.58 | 8.58 | 12.60 |
| 4096 | consistent | 11.61 | 30.12 | 11.28 | 30.14 |
| 4096 | jax_compat | 15.89 | 17.64 | 11.49 | 16.62 |
- 동기 reset(본 구현: episode 경계에서 모든 world가 함께 reset)이면 set_const는 episode당 1회라 비용이 보이지 않음(consistent 동기 ≈ DR 없음).
- 비동기 reset이면 거의 매 step set_const(4096 world에서 step의 100%)가 돌아 consistent가 2.7배 느려짐(11.3 → 30.1 ms). 동기 reset 설계를 택한 이유.
- jax_compat 동기 L=50이 1024·4096 world에서 consistent보다 3–4 ms 느린 것은 원인 미확인(측정 200 step으로 짧음; L=500, 1000 step에서는 차이 없음).

**D. 평가** (Sobol ξ 1024개 × seed 4개, 300 step episode, 임의 선형 정책):
| seed 묶음 | worlds | 시간 (s) | episodes/s |
|---:|---:|---:|---:|
| 1 | 1024 | 12.2 | 336 |
| 2 | 2048 | 7.1 | 578 |
| 4 | 4096 | 4.5 | 905 |
seed 4개를 한 번에 돌리면 2.7배 빠름. 학습 중 평가는 25–30 s(GPU를 다른 학습 6개와 공유, MLP 정책 포함).

**E. episode 중 빠른 DR drift** (4096 world, 매 step random walk): policy step 11.10 → 11.97 ms(+7.8%). 쓴 값과 model에서 다시 읽은 값의 최대 차 6e-8(float32 반올림), 관측 모두 유한, set_const 0회.

**학습 실측** (같은 GPU): 4096 env × 24 step × 2000 iteration = 197M step. 3개 동시(MPS) 7.1 s/iteration → 실행당 약 3.1시간. 6개 동시 8.1–8.4 s/iteration → 실행당 약 6시간(04:35–10:43).

## 9. 남은 일
- **set_const 모드 비교 → jax_compat는 FR3에서 쓸 수 없음** (`runs/fr3_compat.sh`, 실패 로그 `runs/crashed_fr3_compat_nan`): UDR / RSDR × 3 seed를 jax_compat로 시작했으나 6개 모두 첫 iteration에서 정책 std가 NaN이 되어 중단("normal expects all elements of std >= 0"). 원인은 관측이 NaN이 되는 world. `scripts/check_fr3_set_const_nan.py`(600 world, random action 100 step)로 재현:
  | 상자 질량 배율 | 0.5 | 1 | 2 | 3 | 4 | 5 | 6 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | jax_compat: 값이 무한/NaN이 된 world | 0/86 | 0/86 | 1/86 | 0/86 | 4/86 | 28/85 | 41/85 |
  | consistent | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
  질량을 바꾼 뒤 파생 상수(`body_invweight0`, `dof_invweight0`, `body_subtreemass`, `actuator_acc0` 등)를 원래 질량 기준으로 두면 MuJoCo Warp가 무거운 상자에서 발산함. 어느 상수가 원인인지는 분리하지 않음. JAX 원본(MJX)이 같은 상황에서 발산하지 않은 이유도 확인하지 않음(solver 구현 차이로 추정할 뿐). 결론: FR3의 느린 DR(상자 질량)에는 consistent(episode 경계마다 set_const) 필요. §8 C에서 동기 reset이면 그 비용은 보이지 않음. Phase 1 Cartpole(§9)은 jax_compat에서도 문제 없었음.
- Phase 3 (Safe-RSDR)은 Phase 2 통과 판정 후 시작.
- 기록: §6의 실패한 설정들(`Rsdr-FR3-PickCube`, `-IntGrip`, `-GraspBonus`, `-MjlabReward`)은 재현용으로 등록을 남겨 둠. 본 실험 태스크는 `Rsdr-FR3-PickCube-IntGrip-Tanh` + `--agent.algorithm.entropy-coef 0.02`.
