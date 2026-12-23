# LEAP 실기 중단 조건 비교

공식 [LEAP Python API](https://github.com/leap-hand/LEAP_Hand_API/blob/b0d00c881d0119077b2cab771a6de44f5aaec904/python/main.py)와 [Isaac Lab 실기 배포 코드](https://github.com/leap-hand/LEAP_Hand_Isaac_Lab/blob/c576e6a83183ba504aef8f57015f2899b799db1a/source/LEAP_Isaaclab/LEAP_Isaaclab/deployment_scripts/reorient_z.py)를 확인했다. 후자는 current-based position mode, Goal Current 500, 정책 30Hz, 관절별 목표 위치 clipping을 사용한다. 우리가 사용하는 4.8V, 38°C, 속도 raw 8, 단일 읽기 12ms는 이 배포 코드에서 제시한 중단 수치가 아니라 우리 시험용 값이다. 해당 코드에서 같은 소프트웨어 검사를 찾지 못한 것이 이 장치에서 검사 제거가 안전하다는 근거는 아니다.

직전 중앙 50% 수집은 ID 3 전압 4.7V 한 프레임에서 중단됐다. 다른 15축은 5.1~5.2V였고, 이후 토크 OFF 무부하에서 16축 모두 5.1~5.2V였다. 기록으로는 실제 전압 강하와 일시적 읽기 이상을 구별할 수 없다. 자세한 결과는 [수집 분석 JSON](leap_model_middle50_lowvoltage_20261223.json)과 [OFF 읽기 JSON](leap_coverage_voltage_off_20261223.json)에 있다.

사용자가 전압 중단 하한을 낮추도록 요청하여 소프트웨어 하한만 4.8V에서 4.7V로 변경한다. 표시된 전압이 4.7V이면 통과하고 4.6V 이하면 중단한다. 단일 읽기 적용이며 이 값은 공식 LEAP 권장값이 아니다. 목표 전류와 전류 중단값은 각각 raw 500, 온도·속도·통신 등 다른 중단값도 그대로 유지한다. [XC330 설명서](https://emanual.robotis.com/docs/en/dxl/x/xc330-m288/)의 전압 제한 레지스터 범위는 실측 전원계의 안전 범위를 증명하지 않는다.

공식 API는 ID 0·4·8을 좌우축으로 기재한다. 사용자는 현재 실물의 ID 0·4·8은 굽힘축이라고 확인했으므로 공식 모터 순서를 그대로 적용하지 않았다. 기존 모델 범위와 실물의 각 축 방향·영점·물리 범위 전체의 일치는 별도로 검증해야 하며, 중앙 50%는 명목 모델 기준이다. ID 13의 별도 영점 보정도 유지했다.

## 사용자가 제공한 mjlab 저장소 대조

[in-hand-rotation-mjlab](https://github.com/Msornerrrr/in-hand-rotation-mjlab)은 `main` 설명에서 실기 배포 코드를 `v1`에 둔다고 명시한다. 비교한 `v1` 커밋은 `14004fe3bd5ee2ed51d8b7348ca5da34338c7f1e`이다. [수집기](https://github.com/Msornerrrr/in-hand-rotation-mjlab/blob/14004fe3bd5ee2ed51d8b7348ca5da34338c7f1e/real_world/sysid_collect.py)는 손가락별로 개별 관절과 결합 입력을 주며, step ladder, 0.1~3Hz chirp, 다치 PRBS를 사용한다. 진폭은 명목 관절 반범위의 80%이며, 왕복 총 폭이 관절 범위의 80%다. 관절 위치 명령을 범위 안으로 자르고 상위 명령은 20Hz다. 우리는 전 축에 동시 입력하고, 현재 계획은 명목 범위의 중앙 50%, 10Hz 목표 갱신, 80Hz 감시다. 구간 정의와 장치 매핑이 다르므로 상대 수치를 실물에 그대로 복사하지 않는다.

연결된 [mode 5 제어기](https://github.com/Msornerrrr/leap_hand_controller/blob/69cd58be798a44cc7093e26002c40a38ced4ee72/leap_hand/controllers/mode5_rigid/leaphand_node.py)는 현재 관절 위치에서 목표 명령까지의 차이를 0.15rad로 제한하고 위치 목표를 범위 안으로 자른다. 이들은 중단 조건이 아닌 명령 제한이다. 기본 Goal Current는 550, 프로파일 속도는 raw 125다. 현재 사용자가 지정한 500과 우리 프로파일 속도 raw 2는 변경하지 않았다. 본 제어 루프에서 우리와 같은 전압·온도·전류 감시나 단일 12ms 중단은 발견하지 못했다. 읽기 실패 시 재시도 후 이전 데이터를 반환하는 경로가 있어 그 부분을 그대로 복사하면 오래된 상태로 명령할 우려가 있다.

수집기의 상태가 없을 때 명령을 측정값 대신 저장하는 대체 경로는 SysID 데이터 신뢰성을 떨어뜨릴 수 있어 채택하지 않는다. [피팅 코드](https://github.com/Msornerrrr/in-hand-rotation-mjlab/blob/14004fe3bd5ee2ed51d8b7348ca5da34338c7f1e/scripts/sysid_fit_from_log.py)는 강성·감쇠·effort limit·armature·frictionloss 및 지연을 맞춘다. 수집 데이터와 실제 입력의 시간 정렬과 별도 검증 궤적이 필요하다.

해당 저장소의 [실기 변환](https://github.com/Msornerrrr/in-hand-rotation-mjlab/blob/14004fe3bd5ee2ed51d8b7348ca5da34338c7f1e/real_world/deploy.py)은 (0,1), (4,5), (8,9)를 교환하고 엄지 ID 12의 부호를 바꾼다. 이는 그 저장소의 실물·왼손 모델용 변환이며 현재 사용자 장치에 적용할 근거가 아니다. 사용자 확인 사항 외 나머지 축의 방향·영점·실제 범위는 계속 별도 검증이 필요하다.

## 동시 수집 재시험 설정

단일 읽기·쓰기의 소프트웨어 시간 제한을 12ms에서 25ms로 조정했다. 앞선 수집에서 단일 읽기 지연 약 24.7ms로 중단된 사례가 있었고, mjlab 실기 제어기는 동일한 12ms 중단을 두지 않았다. 25ms는 이 프로젝트가 정한 시험값이지 mjlab이나 제조사 권장값이 아니다. 연속 표본 간격 30ms 제한과 장치 watchdog 100ms는 유지하므로 오래된 측정값으로 제어를 계속하는 mjlab의 재시도·캐시 경로를 도입하지 않는다.

전류 제한과 감시 raw 500, 전압 하한 4.7V, 온도, 속도, 관절 모델 검사 및 목표 생성은 그대로다. 실제 모델–모터 방향과 물리 한계의 불확실성은 이 변경으로 해소되지 않는다. 읽기 전용 사전 점검에서 토크 OFF, 하드웨어 오류 0, 전압 5.1~5.2V를 확인했으며 이는 무부하 조건의 측정이다.

실기 재시험은 20초 영점 복귀를 마쳤으나 중앙 구간에서 ID 1의 측정 속도 raw 11이 한도 raw 8을 넘어 중단됐다. 유효 238표본, 23.7초이며 입력 랭크는 5/16으로 계획된 전 범위 데이터가 아니다. ID 1의 유효 표본 기준 최대 목표–실측 오차는 130틱, 중단 순간에는 123틱, 전류 raw 284, 전압 5.1V였다. 16축 토크 OFF와 설정 복원을 확인했다. [중단 분석 JSON](leap_coverage_velocity_stop_20261223.json)

사용자는 mjlab 방식의 실측 위치 기준 목표 제한을 허용했다. 이를 영점 복귀와 중앙 구간에 적용한다. 0.15rad를 초과하지 않는 정수 범위인 97틱으로 10Hz 목표 갱신 때 최신 실측값 기준 목표를 제한하며, 명목 모델 범위도 함께 적용한다. 원래 계획 목표, 제한된 전송 목표, 제한 기준 실측값을 각각 로그에 기록하고 분석에서 대조한다. 감시는 80Hz다. 10Hz 시점의 제한은 이후 관절이 움직이는 동안 실측 오차가 절대 97틱을 넘지 않는다는 보장은 아니다. 전류·속도·전압·통신 중단 기준은 이전 시험과 같다.

제한 적용 후 수집은 1260개 유효 표본(125.9초), 입력 랭크 12/16을 얻은 뒤 ID 2 속도 raw −14가 기존 raw 8 한도를 넘어 중단됐다. 그 프레임의 ID 2 전류는 raw −64, 전압은 5.1V, 목표–실측 차이는 29틱이다. 계획 목표와 실제 목표가 다른 프레임은 1064개이고, ID 1의 유효 표본 최대 목표–실측 차이는 97틱이었다. 토크 OFF와 설정 복원도 확인했다. [분석 JSON](leap_coverage_clipped_velocity_stop_20261223.json)

다음 수집에 한해 `--velocity-stop-raw 20`을 지정해 ±20까지 허용하고 ±21 이상에서 중단한다. 이는 관측된 raw 14보다 여유를 둔 자체 시험값으로, mjlab 또는 제조사의 권장 중단값이 아니다. 다른 명령의 기본 속도 기준은 raw 8로 유지하며, 전류·전압·온도·통신·모델 범위 검사는 유지한다.
