# 킥보드 데이터셋 병합 — 팀원용 실행 가이드

## 이 패키지가 하는 일

기존 AI-Hub **10개 클래스 Baseline**을 수정하지 않습니다. 데이터 출처/클래스/좌표를 확인한 뒤, 다음 두 개의 새 데이터셋을 만듭니다.

- `dataset_11_kickboard`: 10개 기존 클래스 + `kickboard`(ID 10)
- `dataset_6_tw_kickboard`: `person, vehicle(car+truck), two_wheeler(bicycle+motorcycle+kickboard), vertical_obstacle(pole+tree_trunk), bollard, movable_signage`. `barricade`는 제외.

Train/Val/Test는 기존 10종의 이미지·그룹 분할을 **그대로 유지**합니다. AI-Hub 원본 XML의 `scooter`를 10종 데이터에 추가하고, Roboflow에서 검증한 킥보드 이미지는 **Train에만 추가**합니다. RF 이미지는 원본 파일명에서 `.rf.` 앞부분 기준으로 중복 후보를 묶고, 그룹마다 1장만 선택합니다. **파일명 기반 중복 제한은 이미지 유사도 검사와 동등하지 않습니다.**

현재 목표가 1,000장 추가라면 Train 이미지 수는 기존 10,000 + RF 1,000 = **11,000**, Val 1,792, Test 3,906입니다. 숫자는 생성·검증 결과를 기준으로 확정합니다. 팀원 노트북의 예전 방식처럼 AI-Hub Train을 9,000으로 줄여 10,000장을 맞추지 않으므로, 기존 Baseline과 원본 AI-Hub Train을 비교적 일관되게 유지합니다.

## 준비

1. Windows의 원본 `C:\YOLO_dataset_linked`가 정말 **10종**인지 확인합니다. `data.yaml`의 마지막 ID가 `9: barricade`이어야 합니다. 
2. AI-Hub 원본 XML이 `C:\빅분실` 아래에 있는지 확인합니다. CSV나 과거 변환본만으로는 AI-Hub의 `scooter` 84개 객체를 복구할 수 없습니다.
3. Roboflow ZIP을 **압축 해제**해 `data.yaml`, `train/images`, `train/labels`를 갖춘 폴더를 준비합니다. 팀원 예전 노트북의 기본 위치는 `C:\빅분실\roboflow`이므로 다르면 `--rf`로 바꿉니다.
4. Jupyter에서 `!pip install pillow pyyaml` 또는 CMD에서 `py -m pip install pillow pyyaml`.
5. 스크립트는 원본 이미지와 동일한 **NTFS 드라이브**에 출력합니다. `os.link` 실패 시 자동 복사를 하지 않고 중단합니다.

## 1단계. 데이터 검증(학습 데이터 생성 전)

스크립트를 다운로드 폴더에 둔 뒤 CMD 또는 Jupyter `!python`에서 실행합니다.

```bat
python kickboard_pipeline.py audit --base "C:\YOLO_dataset_linked" --xml "C:\빅분실" --rf "C:\빅분실\roboflow" --out "C:\YOLO_kickboard_experiments"
```

결과 확인:

- `C:\YOLO_kickboard_experiments\audit\audit_summary.json`
- `...\audit\roboflow_sample.jpg`
- `...\audit\aihub_scooter_sample.jpg`
- `...\audit\rf_selection_preview.csv`

**반드시 수작업으로 확인:** 원본 `data.yaml`의 킥보드 ID가 맞는가? 오토바이·자전거·사람을 킥보드로 잘못 표시한 박스가 있는가? AI-Hub `scooter`와 Roboflow의 정의가 일치하는가? 사람·차량 등 다른 주요 객체가 RF 사진에 있지만 주석은 빠져 있지는 않은가? 증강/동일 장면 중복은 없는가? 작은 원거리 킥보드 비율이 너무 낮지는 않은가? 다른 클래스 라벨이 실제 존재하면 안전을 위해 자동 중단합니다.

`audit`에서 Roboflow 클래스 명칭을 찾지 못하면 원본 `data.yaml`을 확인하고, *정확한 명칭과 샘플 의미를 검증한 후* `--rf-class "실제명칭"`을 추가합니다. (예: `scooter`는 킥보드인지 오토바이인지 반드시 직접 확인해야 함.)

## 2단계. 두 후보 데이터셋 생성

**1단계의 검증 자료를 실제로 보고 이상 없을 때만** 실행합니다.

```bat
python kickboard_pipeline.py build --base "C:\YOLO_dataset_linked" --xml "C:\빅분실" --rf "C:\빅분실\roboflow" --out "C:\YOLO_kickboard_experiments" --reviewed
```

생성 폴더:

```
C:\YOLO_kickboard_experiments\
  audit\
  dataset_11_kickboard\
    data.yaml
    images\train  images\val  images\test
    labels\train  labels\val  labels\test
    manifest.csv
  dataset_6_tw_kickboard\
    data.yaml
    images\train  images\val  images\test
    labels\train  labels\val  labels\test
    manifest.csv
  build_summary.json
```

데이터셋을 다른 위치로 **이동하거나 복사**했다면 `data.yaml` 절대 경로를 갱신해야 합니다.

```bat
python kickboard_pipeline.py relocate --out "D:\YOLO_kickboard_experiments"
```

Google Colab에서 `/content/YOLO_kickboard_experiments`로 압축 해제했다면 다음과 같이 패치를 적용하면 됩니다.

```python
from pathlib import Path
import yaml
root = Path('/content/YOLO_kickboard_experiments')
for folder in ['dataset_11_kickboard','dataset_6_tw_kickboard']:
    p = root/folder/'data.yaml'
    data = yaml.safe_load(p.read_text(encoding='utf-8'))
    data['path'] = str(p.parent)
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
```

## 3단계. 팀원 전달과 라이선스

```bat
python kickboard_pipeline.py code-pack --out "C:\YOLO_kickboard_experiments"
```

`TEAM_HANDOFF_CODE_ONLY.zip`에는 코드, 설정 설명, 간단 보고서만 들어가며 **AI-Hub/Roboflow 원본 이미지·라벨은 포함되지 않습니다**. 팀원은 동일한 원본 접근 권한을 갖고 개별적으로 데이터셋을 생성할 수 있습니다.

**중요**: AI-Hub FAQ는 원본 및 단순 가공 데이터의 외부 공개·공유·재배포를 제한합니다. 팀 내부 공유도 허용 범위와 이용약관을 확인한 후 진행하세요. Roboflow 데이터도 해당 원본 프로젝트의 라이선스와 저작자 표시 조건을 확인해야 합니다. 권한이 확실하지 않으면 원본·라벨이 담긴 ZIP을 팀원에게 전송하지 말고, 코드와 manifest, 승인된 접근 경로만 공유하는 것이 안전합니다.

## 해석 시 주의

- 11종과 6종의 전체 mAP는 클래스의 정의가 달라 직접 비교하지 않습니다.
- Val/Test의 킥보드 원본 표본 수가 적으므로 추가 독립 평가셋 확보가 필요합니다.
- 기존 10종 Baseline은 현재 진행한 모델 결과(`best.pt`, 학습 로그)를 계속 보존합니다.
- RF에 킥보드만 주석이 있다면, 다른 중요한 객체가 사진 속에 나타나도 정답 박스가 없는 **불완전 주석** 문제가 생길 수 있습니다. 중요한 위험입니다.
- `.rf.` 파일명 기반 그룹핑만으로 이미지 변형·유사도 누수가 완전히 제거되지는 않습니다.
- 소스별 박스 크기 분포 차이는 `audit_summary.json`에서 확인합니다. 작은 객체를 실환경에서 찾는 능력이 자동으로 개선되는 것은 아닙니다.
