# Notebooks — 실험 코드 안내

이 폴더는 **보행 보조 객체 탐지 프로젝트**의 데이터셋 구성, 선정, 모델 학습, 평가 과정을 단계별로 기록합니다.

전체 흐름은 **① AI-Hub 원본 분석·전처리 → ② YOLO11n으로 A/B/C/D 데이터셋 실험 → ③ B 데이터셋 기반 YOLO11n·s·m 및 Faster R-CNN 비교 → ④ 추가 모델 YOLOv8s 실험**입니다. B는 선정된 6클래스 데이터셋으로, A는 10클래스이므로 두 데이터셋의 전체 mAP를 직접 동등하게 비교하지 않습니다.

## 폴더별 안내

| 폴더 | 목적 | 주요 자료 |
|---|---|---|
| [`data_preparation/`](data_preparation/) | 원본 XML/이미지 조사, YOLO 변환, EDA | `01_AIHub_EDA_and_preprocessing.ipynb` |
| [`dataset_selection/`](dataset_selection/) | 10→6클래스 변환, B/C/D 제작 및 YOLO11n 선정 기록 | `MLproject.ipynb`, `YOLOn_Project.ipynb` |
| [`model_comparison/`](model_comparison/) | B 데이터셋의 YOLO11 계열 및 Faster R-CNN 학습·검증·Test 평가 | YOLO11s 및 Faster R-CNN 학습·평가 노트북 |
| [`additional_models/`](additional_models/) | 주 비교 모델 이외에 수행한 실험 | YOLOv8s 노트북(팀원 제공 대기) |
| [`archive/`](archive/) | 실험 초안·중복본·참고용 기록 | 이전 YOLO11s, Faster R-CNN 노트북 |

## 추천 열람 순서

1. [`data_preparation/README.md`](data_preparation/README.md): 원본을 어떻게 조사하고 분할했는지 확인
2. [`dataset_selection/README.md`](dataset_selection/README.md): A/B/C/D 구성과 B 선정 근거 확인
3. [`model_comparison/README.md`](model_comparison/README.md): B의 YOLO11n·s·m/Faster R-CNN 실험 코드 및 평가 방법 확인
4. [`additional_models/README.md`](additional_models/README.md): YOLOv8s 별도 실험 확인
5. [`archive/README.md`](archive/README.md): 보존한 이전 버전 확인

## 실행 전 주의

- **노트북은 기존 실험의 기록이며, 모두 위에서 아래로 즉시 재실행 가능한 일괄 파이프라인은 아닙니다.** 특히 `MLproject.ipynb`에는 탐색·수정·검수용 셀이 혼합되어 있습니다.
- 일부 파일은 Google Colab에서 Google Drive를 마운트하고, 사용자별 데이터셋 ZIP·체크포인트 경로를 변경해야 실행됩니다. Windows 경로를 사용하는 전처리 코드도 있습니다.
- 기존 학습을 재실행할 필요 없이 `best.pt` 또는 `best_weights.pth`를 이용해 **평가 전용 노트북**을 사용할 수 있습니다. 평가 전 데이터 분할과 클래스 ID 순서를 확인하세요.
- 대용량 원본 이미지·라벨 ZIP 및 학습 가중치(`.pt`, `.pth`)는 GitHub가 아닌 접근 권한을 설정한 Google Drive에서 관리합니다. 데이터 공개·재배포 권한을 별도 확인하세요.
- `archive/`의 파일은 현재 추천 실행본이 아닙니다.

## 결과 및 상세 설명

- [데이터셋 정의와 생성 과정](../docs/DATASET.md)
- [전체 실험 기록](../docs/EXPERIMENTS.md)
- [성능 평가 기준과 조건 차이](../docs/EVALUATION_PROTOCOL.md)
- [모델 비교 요약](../docs/MODEL_COMPARISON.md)
- [설정 파일 안내](../config/README.md)
- 모델별 보고서·CSV·그래프는 `../results/`에서 관리합니다.

> **현황:** YOLO11m과 YOLOv8s의 학습 노트북은 팀원에게 전달받는 대로 추가합니다. 보고서가 존재하더라도 학습 코드가 이미 이 폴더에 포함되어 있다는 뜻은 아닙니다.
