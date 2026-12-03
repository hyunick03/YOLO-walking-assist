# 시각장애인 보행 안전을 위한 보행 장애물 탐지 모델 비교

> **연구 진행 중** | AI-Hub 「인도(人道) 보행 영상」 기반 객체 탐지 | 최종 업데이트: 2026-12-04

## 1. 프로젝트 개요

보행 환경의 사람, 차량, 이륜 이동체, 기둥·나무줄기, 볼라드, 이동식 간판을 탐지하는 모델을 학습하고 비교합니다. 목표는 보행 보조 관점에서 **탐지 누락(Recall)**과 **정확한 객체 위치 탐지(mAP)**를 함께 분석하는 것입니다. 현재 YOLO11 계열 모델과 다른 구조의 Faster R-CNN ResNet50-FPN을 비교하는 중입니다. 실시간 보행 안전 성능이 검증된 완성 제품이 아닙니다.

- **데이터 출처**: [AI-Hub 「인도(人道) 보행 영상」 (데이터셋 189)](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=189)
- **핵심 데이터셋**: B — 6개 클래스, Train **10,000장**, Validation **1,792장**, Test **3,906장**
- **비교 모델**: YOLO11n, YOLO11s, YOLO11m(예정), Faster R-CNN ResNet50-FPN(학습 중)
- **주요 평가지표**: Precision, Recall, mAP@0.5, mAP@0.5:0.95, 클래스별 성능, 소형 객체 오류 분석

## 2. 데이터 구성과 6개 클래스

| 클래스 ID (YOLO) | 클래스명 | 통합 대상 |
|---:|---|---|
| 0 | `person` | 보행자 |
| 1 | `vehicle` | 승용차, 트럭 |
| 2 | `two_wheeler` | 자전거, 오토바이, 킥보드 |
| 3 | `vertical_obstacle` | 전봇대·기둥, 나무줄기 |
| 4 | `bollard` | 볼라드 |
| 5 | `movable_signage` | 이동식 간판 |

초기 10클래스 실험(A)에서 6클래스(B)로 라벨 체계를 정비했습니다. B를 **모델 구조 비교의 공통 기준 데이터셋**으로 사용합니다. 원본 AI-Hub 데이터 및 원본/변환 이미지·라벨은 GitHub 저장소에 넣지 않습니다. 상세: [`docs/DATASET.md`](docs/DATASET.md).

## 3. 주요 실험 현황

### 3.1 A/B/C/D — YOLO11n 데이터셋 변경 실험 (Test)

| 실험 | 데이터 변화 | Train | Test Recall | Test mAP50 | Test mAP50-95 |
|---|---|---:|---:|---:|---:|
| A | 초기 10클래스 | 10,000 | 0.5463 | 0.6094 | 0.3578 |
| **B** | **6클래스 기준** | **10,000** | **0.5954** | **0.6688** | **0.3953** |
| C | B + 킥보드 500장 추가 | 10,500 | 0.5966 | 0.6665 | 0.3943 |
| D | C + 광도 증강 1,000장 추가 | 11,500 | 0.5935 | 0.6655 | 0.3936 |

**주의:** A는 클래스 수가 달라 B/C/D와 수치를 직접 대등하게 비교하기 어렵습니다. B/C/D의 수치 차이는 매우 작으며, B는 절대적 우승 모델이 아니라 후속 모델 비교용 **일관된 기준 데이터셋**입니다.

### 3.2 동일 B Validation — YOLO11n vs YOLO11s

| 모델 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLO11n | 0.7282 | 0.5550 | 0.6263 | 0.3691 |
| **YOLO11s** | **0.7794** | **0.6151** | **0.6930** | **0.4226** |

CSV 원본: [`results/B_YOLO11n_vs_s_Val_overall.csv`](results/B_YOLO11n_vs_s_Val_overall.csv), [`results/B_YOLO11n_vs_s_Val_per_class.csv`](results/B_YOLO11n_vs_s_Val_per_class.csv).

### 3.3 Faster R-CNN ResNet50-FPN — 진행 중

- **팀원 원본 실험**: 기존 설정 Batch 4 / 내부 640~1024 / AMP OFF, 1 Epoch Val mAP50 **0.6295**, mAP50-95 **0.3407**; 속도 개선 설정 Batch 16 / 640 패딩 / AMP ON, 1 Epoch Val mAP50 **0.4988**, mAP50-95 **0.2523**.
- **F-2 독립 실험**: Batch 4 / 내부 640~1024 / AMP ON / SGD lr 0.005 / COCO pretrained. 2026-12-03 기준 Epoch 1 Val mAP50-95 **0.3375**, Epoch 2 **0.3514**. **75 Epoch 목표로 학습 중이며 최종 결과가 아닙니다.**
- F-2 고정 임계값 P/R(`conf=0.25`, `IoU=0.5`)은 YOLO 기본 평가의 Precision/Recall과 **동일한 방식이 아닐 수 있어 직접 비교하지 않습니다.** mAR100도 YOLO Recall과 다릅니다.

## 4. 리포지터리 구조

```text
.
├── README.md                      # 프로젝트 소개 및 연구 현황
├── .gitignore                     # 이미지·라벨·가중치·체크포인트 보호
├── requirements.txt               # 실험용 기본 Python 라이브러리
├── notebooks/
│   ├── 01_AIHub_EDA_and_preprocessing.ipynb
│   ├── 02_YOLO11s_B_resume_training.ipynb
│   ├── 03_YOLO11n_vs_s_B_validation.ipynb
│   ├── 04_FasterRCNN_B_original_team_notebook.ipynb
│   └── 05_FasterRCNN_B_F2_AMP_BS4_resume.ipynb
├── scripts/
│   └── build_yolo_hardlink_dataset.py
├── results/
│   ├── B_YOLO11n_vs_s_Val_overall.csv
│   └── B_YOLO11n_vs_s_Val_per_class.csv
├── docs/
│   ├── DATASET.md                 # 데이터 출처, 클래스·분할, 라이선스 주의
│   ├── EXPERIMENTS.md             # 진행 상황과 평가 해석 주의
│   └── GITHUB_UPLOAD_GUIDE.md     # GitHub·Colab 업로드 방법
└── data/
    └── README.md                 # 원본 데이터 미포함 안내
```

노트북의 **실행 출력과 실행 카운트는 정리**했지만, 소스 코드와 실험 설정은 유지했습니다. Colab과 개인 PC의 데이터 경로는 각 환경에 맞게 설정해야 합니다. 일부 이전 노트북은 원래 실험 당시 사용한 폴더 구조를 가정합니다.

## 5. Colab에서 실행하는 방법

1. AI-Hub에서 이용 권한에 따라 데이터를 별도로 내려받아 전처리합니다. 우리 팀에서 만든 6클래스 B ZIP이 있다면 **본인 Google Drive에 별도로 보관**합니다.
2. [Google Colab](https://colab.research.google.com/)에서 필요한 `.ipynb` 파일을 열고 GPU 런타임을 선택합니다.
3. 노트북의 데이터 ZIP 경로, Google Drive 경로를 확인합니다. 예시:
   `MyDrive/Team_Dataset/Dataset/YOLO_dataset_6class.zip`
4. 셀을 위에서부터 실행합니다. Faster R-CNN F-2는 마지막 `train_session()` 셀에서 학습을 시작하며, Drive `checkpoint_last.pth`로 이어 학습할 수 있습니다.
5. 학습 완료 후 Validation 결과를 기록하고, 최종 모델 비교에서 **동일한 평가 조건**을 사용합니다. Test 데이터는 모델 선택·튜닝에 사용하지 않습니다.

> 참고: Faster R-CNN F-2 노트북은 `TOTAL_EPOCHS=75`와 별도로 `MAX_EPOCHS_THIS_SESSION` 설정을 사용합니다. 기본 2이며, 런타임이 오래 유지되는 경우 75로 바꿔 연속 학습할 수 있습니다. 중단된 경우 상위 셀을 재실행한 다음 `train_session()`을 호출합니다. 복구는 마지막 정상 저장 시점부터입니다.

## 6. 재현성과 평가 주의사항

- **데이터 통일**: B Train/Val/Test 고정. Train과 Validation/Test 간 데이터 누출을 피합니다.
- **YOLO vs Faster R-CNN**: 같은 데이터/클래스/평가 기준을 사용하지만, 모델 구조에 따라 배치·리사이즈·학습률은 달리 설정 가능합니다.
- **YOLO class 0~5 → Torchvision Faster R-CNN label 1~6**; 0은 배경이므로 총 `num_classes=7`로 설정합니다.
- **Validation 성능 vs Test 성능**: 분할이 다르므로 섞어서 순위를 매기지 않습니다.
- **실험 1 Epoch vs 75 Epoch**: 진행 단계가 달라 최종 성능으로 단정하지 않습니다.
- **소형 객체 오류**: 기존 B 기준 작은 객체에서 더 높은 미매칭 비율이 관찰됐으며, 이는 원인을 확정하는 인과관계는 아닙니다.
- **학습 모델 가중치**는 Drive에서 따로 관리합니다. 코드만으로 원본 데이터셋·학습 체크포인트가 자동 제공되지는 않습니다.

## 7. 다음 단계

- [x] AI-Hub 데이터 탐색·전처리 및 B 데이터셋 구성
- [x] YOLO11n A/B/C/D 비교 및 B 오류 분석
- [x] B 데이터셋 기반 YOLO11s 학습 및 Validation 비교
- [ ] Faster R-CNN F-2 75 Epoch 학습 종료·성능 정리
- [ ] YOLO11m 학습 및 Validation 평가
- [ ] 모든 후보 모델의 동일 지표 비교 및 최종 Test 평가
- [ ] 추론 시간·모델 크기 등 실용성 비교

## 8. 출처와 데이터 사용 조건

본 프로젝트는 AI-Hub 「인도(人道) 보행 영상」을 이용했습니다. AI-Hub의 데이터 원본은 이용 조건에 따라 재배포가 제한됩니다. 이 리포지터리는 **학습 코드와 연구 과정·집계 결과만** 제공합니다. 이미지와 정답 라벨은 직접 AI-Hub에서 적법한 권한으로 받아야 합니다.

- [AI-Hub 데이터 페이지](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=189)
- [AI-Hub FAQ](https://aihub.or.kr/aihubnews/faq/list.do)
- [AI-Hub 이용 정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do)

**팀 내부용 발표·학습 결과의 공개 범위 및 모델 가중치 재배포 허용 여부는 별도로 확인 후 결정합니다.**
