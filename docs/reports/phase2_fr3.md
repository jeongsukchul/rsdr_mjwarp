# Phase 2 보고 — FR3 + Franka Hand (작성 중, 2026-11-27)

상태: 모델·태스크·DR adapter·평가·테스트 완료. NoDR / UDR / RSDR × 3 seed 학습 진행 중(`runs/fr3`). 벤치마크 매트릭스 A–E는 학습이 끝나 GPU가 비면 측정. 결과 절은 그 뒤 채움.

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
- `Rsdr-FR3-PickCube`: mjlab `make_lift_cube_env_cfg`(Yam lift-cube의 공통 cfg) + FR3 entity. Yam cfg에서 바꾼 것:
  | 항목 | Yam | FR3 |
  |---|---|---|
  | 큐브 | 4 cm, 0.05 kg | 4 cm, 0.1 kg (원본 box 0.096 kg) |
  | 큐브 위치 x / y | 0.2–0.4 / ±0.2 | 0.45–0.65 / ±0.15 |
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
- 점수 J = episode 평균 max(raw reward, 0) / 3. pick reward는 step당 최대 3(lift ≤ 2, lift_precise ≤ 1)이므로 원본과 같은 [0, 1] 범위가 되어 β = −10의 의미가 같음.
- per-episode ξ, 4096 episode마다 GMMVI update. reset이 동기화되어 있으면 각 episode는 직전 update 전에 queue된 ξ로 시작하므로, 현재 sampler 상태의 episode만 쓰면 episode 묶음 3개 중 2개를 버리게 됨(smoke 실행에서 확인: update가 1,500 step마다). 해결:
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

## 6. 결과 (학습 끝난 뒤 작성)

## 7. 벤치마크 매트릭스 A–E (GPU 단독 측정 후 작성)

## 8. 남은 일
