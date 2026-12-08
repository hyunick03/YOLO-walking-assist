# scripts — 데이터셋 구성 및 검증 스크립트

이 폴더에는 **보행 보조 객체 탐지 연구**에서 사용하거나 검토한 데이터셋 구성 보조 스크립트가 들어 있습니다. 모델 학습 및 Test 평가는 [`notebooks/`](../notebooks/)에서 관리하며, 대용량 원본 이미지·라벨·학습 가중치는 GitHub에 포함하지 않습니다.

> **중요:** 이 파일들은 실험 당시의 Windows 로컬 경로와 사전에 준비된 AI-Hub/Roboflow 자료를 전제로 합니다. 데이터를 자동으로 다운로드하지 않으며, Google Colab에서 그대로 실행 가능한 통합 파이프라인으로 간주해서는 안 됩니다.

## 1. 파일 구조

```text
scripts/
├── README.md                          # 이 문서
├── build_yolo_hardlink_dataset.py     # AI-Hub 10클래스 기준 데이터셋 생성 보조
└── kickboard/
    ├── README_팀원용.md               # 킥보드 병합 후보 생성 상세 안내
    ├── kickboard_pipeline.py          # 검사·후보 데이터 생성·경로 갱신·코드 패키징
    ├── 01_audit.bat                   # Windows: 먼저 검사 실행
    └── 02_build_after_review.bat      # Windows: 검사 후 후보 데이터 생성
```

## 2. 스크립트별 역할

| 파일 | 목적 | 사용 시 주의 |
|---|---|---|
| `build_yolo_hardlink_dataset.py` | 기존 2,800장 Train 분할 정보를 보존하면서 AI-Hub 10클래스 데이터셋을 Train 10,000 / Val 1,792 / Test 3,906장으로 구성하는 보조 스크립트 | `C:\YOLO_preprocessed`, `C:\YOLO_dataset` 등 기존 작업 폴더가 필요하며, **Windows 동일 NTFS 볼륨**의 하드 링크 기능을 전제로 함 |
| `kickboard/kickboard_pipeline.py` | AI-Hub XML의 `scooter` 및 Roboflow 킥보드 자료를 점검하고, **11클래스 후보** 및 킥보드를 `two_wheeler`에 통합한 **6클래스 후보**를 생성하는 별도 파이프라인 | 원본 XML·이미지·라벨, Roboflow 데이터와 수동 라벨 검토가 필요함 |
| `kickboard/01_audit.bat` | 위 파이프라인의 `audit` 명령을 Windows에서 실행 | `.bat`에 적힌 `C:\...` 경로를 실행 환경에 맞게 수정해야 함 |
| `kickboard/02_build_after_review.bat` | 검토를 마친 후 `build --reviewed` 실행 | `audit` 결과를 **직접 육안 검토한 후에만** 실행해야 함 |
| `kickboard/README_팀원용.md` | 킥보드 후보 데이터 제작의 실행 방법과 라벨 검증 기준 설명 | 자세한 사용법은 이 파일을 우선 참고 |

## 3. 실제 A/B/C/D 실험과의 관계

연구 전체의 데이터셋 구성은 아래와 같습니다.

| 실험 | 클래스 | Train 이미지 | 설명 |
|---|---:|---:|---|
| **A** | 10 | 10,000 | 초기 AI-Hub 기준 데이터셋 |
| **B** | 6 | 10,000 | 관련 클래스를 통합한 최종 모델 비교용 데이터셋 |
| **C** | 6 | 10,500 | B Train에 킥보드 이미지 500장 추가 |
| **D** | 6 | 11,500 | C Train에 광도 증강 이미지 1,000장 추가 |

이 표는 [`docs/DATASET.md`](../docs/DATASET.md)에 정리된 **실험 기록**입니다.

**`kickboard_pipeline.py`의 기본 동작을 C/D 제작 절차와 혼동하지 마세요.** 현재 스크립트는 기본 `--n-rf 1000`으로 추가 이미지를 선택하여 11클래스와 6클래스 **후보 데이터셋 두 종류**를 만들도록 설계되었습니다. 반면 기존 C/D 기록은 **500장 추가 및 광도 증강 1,000장**입니다. 따라서 이 스크립트를 C와 D의 최종 생성 코드라고 단정하지 않습니다. 실제 C/D 변환·증강 단계와 검증 셀은 [`notebooks/dataset_selection/MLproject.ipynb`](../notebooks/dataset_selection/MLproject.ipynb) 등 당시 노트북 기록과 함께 확인해야 합니다.

### 6클래스 통합 기준

`person`, `vehicle`(car + truck), `two_wheeler`(bicycle + motorcycle, 추가 킥보드 실험), `vertical_obstacle`(pole + tree_trunk), `bollard`, `movable_signage`이며, 초기 10클래스의 `barricade`는 6클래스 변환에서 제외됩니다.

## 4. 실행에 필요한 환경

- `build_yolo_hardlink_dataset.py`: Python과 `pandas`; 사전에 준비된 `image_index.csv`, `classes.txt`, `split_index.csv`, 원본 이미지·YOLO 라벨
- `kickboard_pipeline.py`: Python, `Pillow`, `PyYAML`; AI-Hub 10클래스 Baseline 및 원본 XML, Roboflow 압축 해제 데이터
- Windows 배치파일은 예시 로컬 경로를 사용하므로 다른 팀원 PC에서는 경로를 확인 후 수정해야 합니다.
- 하드 링크는 **원본과 대상이 같은 파일 데이터를 참조**합니다. 링크로 만들어진 이미지도 원본을 덮어쓰지 않도록 주의하세요.

### 킥보드 파이프라인의 안전한 실행 순서(Windows 예시)

1. `kickboard/README_팀원용.md`를 읽고 데이터 출처·라벨·로컬 경로를 확인합니다.
2. `kickboard/01_audit.bat` 또는 동등한 `python kickboard_pipeline.py audit ...` 명령으로 검사 자료를 생성합니다.
3. `audit_summary.json`과 미리보기 이미지를 사람이 직접 확인합니다.
4. 이상이 없고 별도 후보 데이터를 생성할 필요가 있을 때만 `02_build_after_review.bat` 또는 `build --reviewed`를 실행합니다.

기존 B/C/D 데이터셋을 이미 확보했다면 **재생성할 필요는 없습니다.** 이 스크립트를 실행했다고 해서 최종 학습·평가 결과가 자동으로 재현되는 것도 아닙니다.

## 5. GitHub 파일 관리 원칙

- 이 폴더에서는 **스크립트 코드와 설명 문서만** 관리합니다.
- 기존 `notebooks/build_yolo_hardlink_dataset.py`와 이 폴더의 파일은 초기 저장소 ZIP 기준 SHA-256이 동일한 중복본입니다. `scripts/`의 파일을 대표본으로 유지하고 `notebooks/` 중복본은 제거할 수 있습니다.
- 원본 데이터셋, 라벨, 가중치 `.pt`·`.pth`, 실험 실행 결과 폴더는 GitHub가 아닌 허가된 별도 저장소에서 관리합니다.
- AI-Hub/Roboflow 자료를 교수님 또는 팀원에게 공유할 때는 **해당 데이터 이용약관과 재배포 허용 범위**를 확인하세요.
- 데이터셋을 다른 위치로 이동한 경우 YAML의 `path`와 스크립트 경로도 실제 위치에 맞게 갱신해야 합니다.

## 6. 관련 문서

- [데이터셋 구성과 선정 근거](../docs/DATASET.md)
- [전체 실험 기록](../docs/EXPERIMENTS.md)
- [노트북 안내](../notebooks/README.md)
- [평가 기준](../docs/EVALUATION_PROTOCOL.md)
- [킥보드 파이프라인 팀원용 가이드](kickboard/README_팀원용.md)
