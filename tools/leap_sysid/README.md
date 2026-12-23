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

[zero_hold.py](hardware/zero_hold.py) 상단의 `Limits`는 수치 기준, `Checks`는 17개 진단 중단 스위치다. 기본값은 모두 True다. `CHECKS = Checks(tracking_error=False)`처럼 지정하면 영점 추종 오차에 의한 진단 중단만 건너뛴다. 이동량과 내부 궤적 등 나머지 조건은 그대로 적용된다. 파일에 Python의 True 또는 False를 사용한다.

아래 명령은 tools/leap_sysid에서 실행한다.

```bash
python hardware/zero_hold.py
python hardware/zero_hold.py --check --port /dev/ttyUSB0 --id 3
python hardware/zero_hold.py --replay new_logs/zero_hold_3_EXAMPLE.jsonl
python hardware/test_zero_hold.py
```

재생 시 예시 경로를 실제 로그로 바꾼다. 현재 설정으로 기록된 표본만 재검사한다. 원래 중단 이후 동작이나 쓰기 응답 시간은 재현하지 않는다. 미리보기에서 disabled를, 로그 첫 pre 행에서 checks를 확인한다. 일부 검사를 끈 진단 결과는 구동 승인에 사용하지 않는다. 장치 식별, 토크 상태, 하드웨어 오류, 통신 응답, watchdog 및 토크 해제 등은 고정 보호 조건이다. --arm은 모든 스위치가 True일 때만 허용한다.
