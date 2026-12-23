# LEAP Hand SysID와 Sim2Real

저장소 루트에서 아래 명령으로 실행한다. 기존 학습 환경과 별도로 동작하며 기본 경로는 실기와 통신하지 않는다.

```bash
.venv/bin/python -B tools/leap_sysid/offline.py
PYTHONPATH=src .venv/bin/python -B tools/leap_sysid/parity.py
.venv/bin/python -B tools/leap_sysid/hardware/test_read.py
.venv/bin/python -B tools/leap_sysid/hardware/test_offline.py
```

|파일|목적|
|---|---|
|[audit.py](audit.py), [calibration](calibration/)|원본과 분석 입력 해시, 수동 측정, 엄지 회전 경계 확인|
|[fit.py](fit.py), [compare.py](compare.py)|ID 3의 명령·내부 궤적·엔코더 관계 적합, 보류한 진폭에서 MuJoCo와 비교|
|[validate_new.py](validate_new.py)|새 JSONL을 기존 모델로 평가. 재적합 전에 실행|
|[sim/student.py](sim/student.py), [sim/shadow.py](sim/shadow.py)|S9~S14 추론, 실측 로그 재생 및 CPU 큐브 시도. 실기 전송 없음|
|[checks.py](checks.py), [parity.py](parity.py)|좌표, 데이터 분리, 이력 순환 및 원본 정책과 동등성 확인|
|[sim/export.py](sim/export.py)|현재 저장소의 LEAP 모델을 results/export에 별도 생성. 기존 실험 모델은 유지|
|[hardware/read_only.py](hardware/read_only.py)|실제 버스에서 토크 OFF 확인 및 읽기 전용 기록|
|[hardware/controller.py](hardware/controller.py)|ID 3 단일 기준 시험. 기본은 미리보기이며 offline.py에서 호출하지 않음|

## 로컬 자료

이 머신은 입력이 준비되어 있다. 다른 머신에서는 보관한 LEAP_review.zip을 별도 디렉터리에 풀고 아래 명령으로 데이터만 복원한다. 기존 자료가 없는 새 작업 사본에서 실행한다.

```bash
KIT=/path/to/LEAP_review
cp -an "$KIT"/{archive,reference,weights,results,sha256.json} tools/leap_sysid/
.venv/bin/python -B tools/leap_sysid/audit.py
```

로컬의 PACKAGE.local.md, INDEX.md, REVIEW.html은 최초 패키지의 설명과 코드 스냅샷이다. 현재 실행 코드는 이 디렉터리의 Python 파일이다. archive에는 중단된 실험과 과거 구동 코드도 있다. 기록 검토용으로만 사용한다. 원본 해시 검사는 입력 자료에 적용한다. 수정 가능한 코드와 재생성한 결과는 검사 대상에서 제외한다.

results의 분석 파일은 재실행 시 갱신된다. 별도 실측은 new_logs에 보관하고 archive는 그대로 둔다. 새 데이터, 로컬 문서, 가중치, 모델, 과거 코드 사본은 이 디렉터리의 .gitignore로 제외한다.

실기 통신을 하려면 별도 SDK 환경이 필요하다. 전 관절 영점과 초기 파지는 검증되지 않았다. ID 3에서 내부 궤적 한계로 중단된 이력이 있다. 실제 현장과 전원 차단 수단을 확인하기 전에 구동하지 않는다. 모의 시험의 통신 오류 출력은 오류 주입 검사이며 실제 장치 상태를 나타내지 않는다.

## 영점 유지 진단

[zero_hold.py](hardware/zero_hold.py) 상단의 `Limits`는 수치 기준, `Checks`는 8개 진단 중단 스위치다. 기본값은 모두 True다. `CHECKS = Checks(profile_travel=False)`처럼 지정하면 내부 목표 궤적이 영점에서 벗어났을 때의 진단 중단을 건너뛴다. 파일에 Python의 True 또는 False를 사용한다.

아래 명령은 tools/leap_sysid에서 실행한다.

```bash
python hardware/zero_hold.py
python hardware/zero_hold.py --check --port /dev/ttyUSB0 --id 3
python hardware/zero_hold.py --replay new_logs/zero_hold_3_EXAMPLE.jsonl
python hardware/test_zero_hold.py
```

재생 시 예시 경로를 실제 로그로 바꾼다. 현재 설정으로 기록된 표본만 재검사한다. 원래 중단 이후 동작이나 쓰기 응답 시간은 재현하지 않는다. 미리보기에서 disabled를, 로그 첫 pre 행에서 checks를 확인한다. 일부 검사를 끈 진단 결과는 구동 승인에 사용하지 않는다. 장치 식별, 토크 상태, 하드웨어 오류, 통신 응답, watchdog 및 토크 해제 등은 고정 보호 조건이다. --arm은 모든 스위치가 True일 때만 허용한다.

### 16축 영점 유지

`--id all`은 ID 0~15를 한 번에 선택한다. 생략 시 기존처럼 ID 3만 선택한다. 아래 명령은 각각 미리보기, 토크 OFF 상태 읽기, 모의 버스 테스트다.

```bash
python hardware/zero_hold.py --id all
python hardware/zero_hold.py --id all --check --port /dev/ttyUSB0
python hardware/test_zero_hold.py
```

토크를 켜기 전 현재 목표 레지스터가 측정 위치와 일치하는지 확인한다. 토크를 켠 뒤 최종 영점 목표를 한 번 직접 보낸다. 토크 OFF에서 다른 Goal Position을 미리 쓰는 동작은 하지 않는다. ID 13은 현재 회전수에 가장 가까운 4096의 배수, 나머지는 2048틱이다. 시작 위치와 영점 오차를 ID별로 표시한다.

실기 모드는 `--check` 대신 `--arm`과 대화형 확인 `HOLD-all`이 필요하다. 현재 16축 구동은 모의 시험만 마쳤다. 개별 관절에서 설정과 영점을 검증하고, 16축 동시 부하에 대한 전원 용량, 전체 이동 경로, 독립 전원 차단 수단을 확인한 뒤 손과 물체를 치운 상태에서만 사용한다. 한 축 시험에 쓰인 PD 값이 모든 축에서 검증된 것은 아니다.

토크 ON과 목표 위치는 각각 별도의 Sync Write를 사용한다. 매 단계 직후 16축 상태를 Sync Read로 확인한다. 각 모터의 내부 PD가 목표를 유지하며 호스트는 10초간 상태를 감시한다. 일부 모터만 명령을 받거나 통신이 끊길 수 있으므로 동시 적용을 보장하지 않는다. 이상 발생 시 전체 OFF를 시도한다. OFF 미확인 경고나 예상하지 못한 움직임이 있으면 즉시 현장에서 전원을 차단한다. 전체 OFF 확인 전에는 기존 설정을 복원하지 않는다. 로그는 new_logs에 저장하며 `--replay`로 16축 프레임을 재검사할 수 있다.

토크 OFF 정지 검사에서는 기존 목표와 내부 궤적을 기록한다. 토크를 켤 때 기존 목표가 현재 위치와 일치하는지 확인하고, 활성화 상태를 읽은 직후 최종 목표를 직접 기록한다. ZERO_HOLD는 이후 목표 위치 읽기값과 전류·속도·온도·전압·통신 상태를 감시한다. ID 3 동적 SysID도 같은 명령 순서로, 현재 목표를 유지한 채 토크를 켠 뒤 중심 목표와 파형 목표를 보낸다.

`--id all --model-recovery --hold-seconds 20`은 모델 범위 안의 영점 목표로 복귀한다. 시작 위치가 모델 범위 밖이면 시작점에서 바깥쪽 2틱을 넘지 못하게 하며, 위치와 내부 궤적은 각각 모델 범위에 진입한 뒤 다시 벗어나면 중단한다. 토크 ON과 최종 영점 목표 사이의 기존 목표는 범위 밖일 수 있지만 최종 목표는 반드시 범위 안이어야 한다. 명령·위치·내부 궤적은 표본 주기로 검사한다. 모델 틱 변환은 [model_joint_limits.json](model_joint_limits.json)의 명목 영점에 기반하며 실제 기계적 한계의 검증을 대신하지 않는다.

ID 3 동적 SysID는 `zero_hold.py`의 Goal Current와 전류·속도·온도·전압·통신 제한을 사용한다. `--block`은 중심 2046틱에서 진폭 10·11·12틱, 주파수 0.4·0.6·0.8Hz 조합을 하나씩 선택한다. 블록 9는 10틱, 0.4Hz 반복이다. 각 블록은 세 주기이며 수집 로그는 `new_logs`에 기록한다. `fit.py`는 Goal Current가 다른 실험 로그를 혼합하지 않는다. 기존 모델에 설정 정보가 없으면 학습 시 Goal Current 80으로 간주하며, 설정이 다른 로그는 `validate_new.py`에서 거부한다.

### 16축 동시 SysID

`hardware/multi_sysid.py`는 토크 OFF에서 읽은 현재 자세를 중심으로 각 축에 독립적인 정수 입력을 적용한다. 각 축의 명령은 기본 중심 ±2틱이며 `--amplitude 4`로 ±4틱을 선택할 수 있다. 명령은 0.1초당 최대 1틱 바뀐다. 0.5초마다 독립적인 새 목표를 만들며 80Hz로 10초간 위치·내부 궤적·전류 등을 기록한다. 내부 궤적이나 실제 이동이 명령 범위에 들어갈 것이라는 보장은 없다. ID 3의 0.8Hz 시험에서 내부 궤적이 명령 범위를 벗어났다. 전체 손의 이동 경로와 기계적 여유를 확인한 뒤 사용한다.

`--axis-amplitudes`에는 축별 진폭 16개를 쉼표로 구분해 지정할 수 있다(각각 1~50틱). 20틱 이상은 아래 장시간 설정에서만 허용한다. 현재 수집 코드는 같은 읽기 패킷에서 Present PWM과 Velocity Trajectory도 기록한다. 이 항목이 없는 이전 로그도 분석할 수 있다.

16축 ±20틱 장시간 시험은 `--amplitude 20 --duration-seconds 144 --epoch-seconds 6`으로 선택한다. 6초마다 새 목표를 선택하고 0.1초당 최대 1틱으로 이동 명령을 바꿔, 최악의 경우에도 반전 후 약 2초간 목표 명령을 유지한다. 명령 유지가 실제 관절의 목표 도달을 뜻하지는 않는다. 기존 전류·속도·온도·전압·통신 감시 조건은 공유하며, 실행 시간에 맞춰 최대 토크 활성 시간을 144.25초로 둔다.

±50틱 시험은 `--amplitude 50 --duration-seconds 288 --epoch-seconds 12`로 선택한다. 최대 10초 동안 명령을 반전한 뒤 최소 2초간 목표 명령을 유지하며, 최대 토크 활성 시간은 288.25초다. 이 명령 범위가 각 관절의 실제 안전 범위에 들어간다는 것을 코드가 보증하지 않는다.

이 수집기는 ZERO_HOLD의 설정과 감시·OFF 복구 코드를 공유한다. 미리보기는 쓰지 않으며, 실기 시험에는 `--arm`과 `SYSID-ALL` 확인이 필요하다. 데이터는 `new_logs/multi_sysid_*.jsonl`에 남고, 도중 중단된 파일은 분석기에서 거부한다.

장시간 수집 중에는 Python 순환 참조 가비지 컬렉션을 일시 중지하고 OFF 복구 후 원래 상태로 되돌린다. 이는 측정 지연을 줄이기 위한 조치로, 통신 지연 제한을 바꾸지 않는다. 중단된 기록의 유효한 앞부분을 진단할 때만 분석기에 `--allow-partial`을 주며, 보고서에는 partial 상태와 제외된 실패 프레임 수가 표시된다. OFF 및 설정 복원이 확인되지 않은 기록은 거부한다.

```bash
python tools/leap_sysid/hardware/multi_sysid.py
python tools/leap_sysid/hardware/multi_sysid.py --arm --port /dev/ttyUSB0
python tools/leap_sysid/analyze_multi_sysid.py path/to/multi_sysid.jsonl --out /tmp/multi_sysid_report.json
```

분석기는 입력 행렬과 회귀 행렬의 랭크, 축별 추종 오차·전류를 보여준다. 회귀 행렬이 완전 랭크면 앞 70%로 학습한 1스텝 선형 모델의 뒤 30% 오차를 보고한다. 훈련 구간 후반 20%로 정규화 강도를 고른 변화량 모델과 직전 위치를 유지하는 기준도 비교한다. 기록된 미래 명령을 안다고 가정한 0.1초·0.5초 다단계 예측 오차도 보고한다. 이는 진단 모델이며 이 결과만으로 전체 물리 파라미터의 식별이나 다른 동작의 예측 성능을 보장하지 않는다.

### 명목 모델 중앙 50% 수집

`hardware/model_coverage_plan.py`는 각 모델 관절 범위에서 하한·상한 양쪽 25%를 뺀 중앙 50%와 24개 입력 구간을 계산한다. 4096틱/회전, ID 13의 현재 회전수, `model_joint_limits.json`의 명목 영점을 사용한다. 물리 영점·방향 및 실제 가동 범위가 이 명목 변환과 일치하는지 별도로 확인해야 한다. 모델 관절 한계는 실기 기계 한계나 손가락 간 충돌 범위를 보증하지 않는다.

`hardware/model_coverage_sysid.py --check --port /dev/ttyUSB0`는 장치를 읽기만 하며 구간과 시작 위치의 모델 범위 이탈을 출력한다. 기존 `--arm` 구현은 20초 영점 복귀 후 토크를 끄지 않고 각 중앙 구간을 왕복하도록 되어 있으나, 아래 이유로 현재 차단되어 있다. 초기 위치가 이미 모델 범위 밖인 축은 영점 복귀 단계에서만 시작 위치 바깥쪽 2틱까지 허용하고, 범위에 들어온 위치·궤적이 재이탈하거나 중앙 구간 시험 중 명령·측정 위치·내부 궤적이 모델 범위 밖이면 전체 OFF를 시도하는 방식이었다. 이 검사는 80Hz의 이산 표본이므로 표본 사이 이동이나 토크 OFF 후 자세를 보장하지 않는다.

중앙 구간 시험은 24구간 × 120초, 총 48분이다. 수집기는 동일한 전류 상한·중단 기준 raw 500과 기존 속도·온도·전압·통신 기준을 사용한다. 감시는 80Hz, 기록은 10Hz다. 데이터 분석기는 기록 주기를 기준으로 0.1초·0.5초 예측을 평가하고, 전체 범위 대비 실제 위치가 중앙 구간과 겹친 범위를 출력한다. 사용자 확인 전에는 실기 가동하지 않는다.

**실기 `--arm` 보류:** 위의 기존 50% 동시 궤적은 기록을 명목 MuJoCo 모델로 재생했을 때 손가락 형상 겹침이 확인됐다. 이에 해당 `--arm`은 포트를 열기 전에 오류로 종료한다. `--check`와 기존 로그 분석은 계속 이용할 수 있다. 새 후보를 실기 수집기에 연결하기 전에는 실제 관절 방향·영점 및 충돌 형상 대조가 필요하다.

### 오프라인 충돌 검사와 후보 생성

아래 명령은 MuJoCo만 사용하며 모터에 연결하거나 명령을 보내지 않는다. 원본 LEAP MJCF와 메시가 없는 시스템에서는 4.0.1로 컴파일하고 SHA-256 메타데이터가 함께 있는 `results/leap_hand_collision_20261223.mjb`를 `--model`로 지정한다. 이 바이너리와 실제 수집 로그는 git에 들어가지 않는다.

```bash
.venv/bin/python tools/leap_sysid/sim/inspect_collisions.py \
  tools/leap_sysid/new_logs/model_coverage_EXAMPLE.jsonl \
  --model tools/leap_sysid/results/leap_hand_collision_20261223.mjb \
  --out /tmp/leap_collision_report.json
.venv/bin/python tools/leap_sysid/sim/plan_collision_screen.py \
  --model tools/leap_sysid/results/leap_hand_collision_20261223.mjb \
  --trials 1024 \
  --out /tmp/leap_candidate_plan.json
.venv/bin/python tools/leap_sysid/sim/check_combined_stages.py \
  /tmp/leap_candidate_plan.json \
  --model tools/leap_sysid/results/leap_hand_collision_20261223.mjb \
  --out /tmp/leap_combined_plan.json
```

검사기는 기본 MJCF에서 빠진 엄지의 충돌 형상도 포함해 손가락 간 및 일부 손가락–손바닥 형상 거리를 직접 계산한다. 후보 생성기는 16축에 서로 다른 주파수를 주고 범위와 주파수를 각각 확대하며, 형상 간 5mm 여유·모델 관절 범위·전송 목표 랭크·지정 속도 한도를 검사한다. `passes`는 어디까지나 **명목 시뮬레이션의 유한 표본 검사** 통과다. 실물 형상, 정확한 좌표 변환, 실제 동역학, 외부 물체 및 샘플 사이 충돌은 보증하지 않는다. 후보 생성 및 검사는 실기 수집기를 구동하지 않는다.
