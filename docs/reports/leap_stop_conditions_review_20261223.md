# LEAP 실기 중단 조건 비교

공식 [LEAP Python API](https://github.com/leap-hand/LEAP_Hand_API/blob/b0d00c881d0119077b2cab771a6de44f5aaec904/python/main.py)와 [Isaac Lab 실기 배포 코드](https://github.com/leap-hand/LEAP_Hand_Isaac_Lab/blob/c576e6a83183ba504aef8f57015f2899b799db1a/source/LEAP_Isaaclab/LEAP_Isaaclab/deployment_scripts/reorient_z.py)를 확인했다. 후자는 current-based position mode, Goal Current 500, 정책 30Hz, 관절별 목표 위치 clipping을 사용한다. 우리가 사용하는 4.8V, 38°C, 속도 raw 8, 단일 읽기 12ms는 이 배포 코드에서 제시한 중단 수치가 아니라 우리 시험용 값이다. 해당 코드에서 같은 소프트웨어 검사를 찾지 못한 것이 이 장치에서 검사 제거가 안전하다는 근거는 아니다.

직전 중앙 50% 수집은 ID 3 전압 4.7V 한 프레임에서 중단됐다. 다른 15축은 5.1~5.2V였고, 이후 토크 OFF 무부하에서 16축 모두 5.1~5.2V였다. 기록으로는 실제 전압 강하와 일시적 읽기 이상을 구별할 수 없다. 자세한 결과는 [수집 분석 JSON](leap_model_middle50_lowvoltage_20261223.json)과 [OFF 읽기 JSON](leap_coverage_voltage_off_20261223.json)에 있다.

사용자가 전압 중단 하한을 낮추도록 요청하여 소프트웨어 하한만 4.8V에서 4.7V로 변경한다. 표시된 전압이 4.7V이면 통과하고 4.6V 이하면 중단한다. 단일 읽기 적용이며 이 값은 공식 LEAP 권장값이 아니다. 목표 전류와 전류 중단값은 각각 raw 500, 온도·속도·통신 등 다른 중단값도 그대로 유지한다. [XC330 설명서](https://emanual.robotis.com/docs/en/dxl/x/xc330-m288/)의 전압 제한 레지스터 범위는 실측 전원계의 안전 범위를 증명하지 않는다.

공식 API는 ID 0·4·8을 좌우축으로 기재한다. 사용자는 현재 실물의 ID 0·4·8은 굽힘축이라고 확인했으므로 공식 모터 순서를 그대로 적용하지 않았다. 기존 모델 범위와 실물의 각 축 방향·영점·물리 범위 전체의 일치는 별도로 검증해야 하며, 중앙 50%는 명목 모델 기준이다. ID 13의 별도 영점 보정도 유지했다.
