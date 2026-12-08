# 실험 설계 및 결과 기록

> **프로젝트:** 시각장애인 보행 보조를 위한 객체 탐지 데이터셋 선정 및 모델 비교  
> **자료 기준일:** 2026-12-08  
> **실험 흐름:** ① YOLO11n으로 A/B/C/D 데이터셋 비교 → ② 선정된 B 데이터셋으로 YOLO11n·s·m 및 Faster R-CNN 비교  
> **상태:** 핵심 4개 모델의 75 Epoch 학습 및 Test 평가 결과 확보. 동일 평가 조건·Test 파일 일치 여부 등 추가 검증은 별도 과제.

이 문서는 **데이터셋을 왜 B로 선택했는지**, **각 모델을 어떤 조건에서 학습·평가했는지**, **현재 확보한 성능 수치의 의미와 한계**를 기록한다. 데이터 출처·클래스 매핑·분할 방식은 [`DATASET.md`](DATASET.md)를 참고한다.

## 1. 전체 실험 설계

| 단계 | 바꾸는 요소 | 공통 기준 | 분석 목적 |
|---|---|---|---|
| **1단계: 데이터셋 선정** | A, B, C, D 데이터셋 | YOLO11n 구조 | 클래스 통합 및 킥보드·증강 데이터 추가 효과 파악 |
| **2단계: 모델 비교** | YOLO11n, YOLO11s, YOLO11m, Faster R-CNN | 선정된 B의 6개 클래스 | 탐지 성능과 모델별 특성 비교 |
| **추가 실험** | YOLOv8s | B의 6개 클래스 | 이전 세대 YOLO 구조의 참고 성능 확인 |

단계 1과 2를 구분하는 이유는 **데이터 구성 변경에 의한 차이**와 **모델 구조 변경에 의한 차이**를 혼동하지 않기 위해서다. 추가 실험인 **YOLOv8s는 YOLO11s가 아니다.**

## 2. 1단계 — YOLO11n으로 A/B/C/D 데이터셋 선정

### 2.1 데이터셋별 구성

| 실험 | 객체 클래스 | Train | Validation | Test | 데이터셋 특성 |
|:---:|---:|---:|---:|---:|---|
| **A** | 10 | 10,000 | 1,792 | 3,906 | 원래 10개 객체 클래스를 사용하는 초기 실험 |
| **B** | 6 | 10,000 | 1,792 | 3,906 | 객체 클래스를 보행 보조 목적에 맞게 통합한 기준 데이터셋 |
| **C** | 6 | 10,500 | 1,792 | 3,906 | B Train에 킥보드 이미지 500장 추가 |
| **D** | 6 | 11,500 | 1,792 | 3,906 | C Train에 광도 증강 이미지 1,000장 추가 |

이 수량과 구성은 기존 프로젝트 실험 기록 기준이다. **B/C/D가 동일한 Val/Test를 사용하도록 설계되었으나**, 모든 이미지와 라벨의 완전한 일치 여부는 파일 목록·해시 점검이 필요하다.

### 2.2 기록된 YOLO11n Test 성능

| 데이터셋 | Precision | Recall | mAP50 | mAP50-95 |
|:---:|---:|---:|---:|---:|
| A (10클래스) | 0.6858 | 0.5463 | 0.6094 | 0.3578 |
| **B (6클래스)** | **0.7393** | 0.5954 | **0.6688** | **0.3953** |
| C (6클래스) | 0.7307 | **0.5966** | 0.6665 | 0.3943 |
| D (6클래스) | 0.7387 | 0.5935 | 0.6655 | 0.3936 |

**B 선정 해석:** B/C/D는 동일한 6클래스 체계에서 mAP50-95가 0.3936~0.3953으로 매우 가까웠다. 학습 이미지가 더 많은 C/D에서 일관된 성능 향상이 확인되지 않았으므로, **추가 데이터 구성·관리 비용이 상대적으로 적은 B**를 후속 모델 비교의 기준으로 삼았다. C의 Recall(0.5966)이 B(0.5954)보다 근소하게 높으므로 B가 모든 지표에서 최고였다고 설명하지 않는다.

**필수 주의사항**

- A는 **10클래스**, B/C/D는 **6클래스**이므로 A와 B의 전체 mAP를 같은 의미의 우열로 직접 비교하지 않는다.
- A의 결과 보고서에는 **75 Epoch까지 학습(초기 목표 100 Epoch)**했다고 기록되어 있다. A의 당시 세부 학습 인자는 전부 확인되지 않았다. B/C/D는 기존 실험 문서에서 YOLO11n·75 Epoch·seed 42로 기술되어 있으나, 세부 설정은 개별 로그를 우선한다.
- 이 단계에서 **Test 지표를 참고해 B를 선정**했으므로, 같은 Test를 이후 완전히 사용되지 않은 독립 홀드아웃으로 소개하지 않는다. 별도의 외부 평가셋이 있으면 일반화 성능 검증에 도움이 된다.

### 2.3 추가로 보존할 1단계 자료

- 실험별 YOLO11n 학습 노트북 및 `best.pt` 보관 위치 기록
- A/B/C/D의 원본 결과표, 클래스별 지표, 학습 곡선, 혼동행렬
- C에서 추가한 킥보드 라벨 매핑과 D의 광도 증강 방식·파라미터
- B/C/D의 Val·Test 동일성을 확인할 수 있는 파일 목록 및 라벨 검증 기록

자료의 GitHub 권장 보관 위치: `results/dataset_selection/A/`, `B/`, `C/`, `D/` (공개 가능한 소규모 수치·그래프 중심). 대용량 데이터 및 가중치는 권한 제한된 별도 저장소에 보관한다.

---

## 3. 2단계 — B 데이터셋 기반 핵심 4개 모델 비교

### 3.1 공통 데이터와 클래스 정의

B 데이터셋 기준 **Train 10,000장 / Validation 1,792장 / Test 3,906장**을 사용한 결과가 보고되어 있다.

| YOLO ID | 클래스 | Faster R-CNN 객체 ID |
|---:|---|---:|
| 0 | `person` | 1 |
| 1 | `vehicle` | 2 |
| 2 | `two_wheeler` | 3 |
| 3 | `vertical_obstacle` | 4 |
| 4 | `bollard` | 5 |
| 5 | `movable_signage` | 6 |

Faster R-CNN은 배경에 ID 0을 사용하므로 **6개 객체 + background = `num_classes=7`**이다. 데이터 위치는 사람마다 다르며, 절대경로는 공개 다운로드 링크가 아니다.

### 3.2 모델별 학습 조건

| 모델 | 완료 Epoch | 입력 설정 | Batch | 학습 설정·장치 | 최적 가중치 선정 |
|---|---:|---|---:|---|---|
| YOLO11n | 75 | `imgsz=640` | 개별 원본 로그 확인 필요 | B 기준선. 모델별 기존 로그 참고 | `best.pt` |
| **YOLO11s** | **75** | `imgsz=640` | **16** | SGD `lr0=0.01`, seed 42, AMP, deterministic; 보고서상 Colab 환경 | **Epoch 64**, `best.pt` |
| **YOLO11m** | **75** | `imgsz=640` | **16** | SGD `lr0=0.01`, seed 42, deterministic; 학습 T4 | **Epoch 56**, `best.pt` |
| **Faster R-CNN ResNet50-FPN** | **75** | 내부 리사이즈 `min_size=640`, `max_size=1024` | **4** | SGD 초기 LR 0.005, AMP, seed 42, backbone 3개 stage 학습 가능 | **Epoch 4**, `best_weights.pth` |

- YOLO11s의 실제 학습 세부 옵션은 `train_args.yaml`, Faster R-CNN은 `experiment_config.json`을 우선한다.
- YOLO11s Test 평가 환경: Ultralytics 8.4.230, PyTorch 2.14.1+cu130, NVIDIA L4, 평가 Batch 16.
- YOLO11m 보고서 기록: Ultralytics 8.4.212, PyTorch 2.14.1+cu130, 학습 Tesla T4.
- Faster R-CNN Test 평가: TorchMetrics/COCO 방식, CUDA, 평가 Batch 2. PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130.
- **75 Epoch 완료는 75 Epoch의 모델을 최종 평가했다는 뜻이 아니다.** Validation 성능이 가장 높은 Epoch의 체크포인트를 Test 평가에 사용했다.

### 3.3 전체 Validation 성능

| 모델 | Val Precision | Val Recall | Val mAP50 | Val mAP50-95 | 수치 출처·기준 |
|---|---:|---:|---:|---:|---|
| YOLO11n | 0.7282 | 0.5550 | 0.6263 | 0.3691 | 기존 B Validation 비교 CSV |
| YOLO11s | 0.7794 | 0.6151 | 0.6930 | 0.4226 | 기존 B Validation 비교 CSV |
| YOLO11m | 0.7876 | 0.6693 | 0.7375 | 0.4583 | YOLO11m 결과 보고서 |
| Faster R-CNN | 0.4635¹ | 0.8132¹ | 0.6826 | 0.3804 | **최고 Val Epoch 4** 기록 |

¹ Faster R-CNN의 P/R은 `confidence=0.25`, 매칭 `IoU=0.50` 고정 임계값이며, YOLO의 기본 P/R 요약과 **정의가 다를 수 있으므로 직접 순위를 매기지 않는다**.

YOLO11s 평가 보고서의 최고 Epoch 64 원본 로그는 Val mAP50 **0.6932**, mAP50-95 **0.4226**, Precision **0.7785**, Recall **0.6155**를 기록한다. 위 표의 **0.6930** 등은 별도로 저장된 `B_YOLO11n_vs_s_Val_overall.csv` 값이므로, 서로 다른 평가/기록 시점 값을 혼합해 같은 측정이라고 취급하지 않는다.

### 3.4 전체 Test 성능 (각 실험의 보고값)

| 모델 | Test Precision | Test Recall | Test mAP50 | Test mAP50-95 |
|---|---:|---:|---:|---:|
| YOLO11n | 0.7393 | 0.5954 | 0.6688 | 0.3953 |
| **YOLO11s** | **0.7776** | **0.6667** | **0.7365** | **0.4578** |
| **YOLO11m** | **0.8043** | **0.7043** | **0.7792** | **0.4971** |
| Faster R-CNN | 0.4278¹ | 0.8549¹ | 0.7247 | 0.4057 |

¹ Faster R-CNN P/R은 `conf=0.25`, `IoU=0.50` 고정 매칭 결과이며 YOLO 기본 P/R과 평가 정의가 달라 **같은 열에 기록하되 직접 비교하지 않는다**. Faster R-CNN은 같은 Test에서 F1 **0.5702**(고정 임계값), COCO-style mAR100 **0.5242**를 추가로 기록했다. 해당 수치를 YOLO Recall과 동일 지표로 간주하지 않는다.

**YOLO11n 수치 차이:** 후속 YOLOv8s 보고서에서 동일 평가 조건으로 다시 측정한 YOLO11n의 Test 값은 mAP50 **0.6671**, mAP50-95 **0.3963**이다. 위 표의 **0.6688/0.3953**은 기존 B 보고값으로, 장치·Ultralytics 버전·평가 시점 차이를 표시하여 추적한다.

**해석:** 현재 수집된 Test mAP50-95 기록에서는 YOLO11m **0.4971**, YOLO11s **0.4578**, Faster R-CNN **0.4057**, YOLO11n **0.3953**이다. 이는 **개별 실험에서 보고된 값의 정렬**이며, 최종 공정한 순위·현장 적합성 결론은 동일 Test 이미지·정답 라벨 및 평가 설정, 속도 측정을 검증한 다음 확정한다.

### 3.5 보행 장애물 클래스별 Test AP50-95

| 클래스 | YOLO11n² | YOLO11s | YOLO11m | Faster R-CNN |
|---|---:|---:|---:|---:|
| `person` | 0.3945 | 0.4657 | 0.5142 | 0.4390 |
| `vehicle` | 0.6037 | 0.6578 | 0.6950 | 0.5852 |
| `two_wheeler` | 0.3218 | 0.4015 | 0.4449 | 0.3453 |
| `vertical_obstacle` | 0.3764 | 0.4028 | 0.4286 | 0.3597 |
| `bollard` | 0.3406 | 0.4081 | 0.4399 | 0.3540 |
| `movable_signage` | 0.3407 | 0.4113 | 0.4599 | 0.3508 |

² YOLO11n 클래스별 수치는 `B_YOLOv8s_결과보고서.docx`에서 YOLO11n을 재평가한 값으로, 위 3.4의 기존 B 전체 수치와 평가 시점이 다르다. 클래스별 표는 **취약 클래스 경향을 참고하는 용도**이며, 동일 평가 재실행 결과로 모두 통일된 표가 아니다.

- 네 개 모델의 기록 모두 `vehicle` AP50-95가 다른 클래스보다 높다.
- `two_wheeler`는 YOLO11s에서 AP50-95 **0.4015**로 기록되었고, YOLO11m은 **0.4449**, Faster R-CNN은 **0.3453**이다. 보행 보조와 관련된 중요한 분류이므로 추후 Recall 및 오탐·미탐 사례를 함께 분석한다.
- `bollard`, `movable_signage`는 전체 mAP뿐 아니라 실제 장면에서 놓친 객체가 있는지 시각적으로 확인해야 한다.

### 3.6 학습 곡선 및 최적 체크포인트 해석

- **YOLO11s:** Val mAP50-95가 Epoch 64에서 **0.4226** 최고, Epoch 75의 로그에서는 **0.4160**으로 소폭 감소. 최종 평가에는 `best.pt` 사용.
- **YOLO11m:** 보고서상 Val 최고 성능은 Epoch 56에서 **약 0.4582**, 이후 Epoch 75에서 약 **0.451**. 최종 평가에는 `best.pt` 사용.
- **Faster R-CNN:** Val mAP50-95가 Epoch 4에서 **0.3804**로 최고, Epoch 75에서는 **0.3026**. Train Loss는 마지막 Epoch에서 **0.3122**로 기록됨. Train Loss 감소만으로 일반화 성능의 지속 향상을 보장하지 않는 사례다.

위 해석에서 최적 모델 선택 기준은 **Validation mAP50-95**이며, Test 성능으로 최적 Epoch를 선택하지 않는다.

---

## 4. 추가 실험 — YOLOv8s

`YOLOv8s`는 이름이 비슷한 `YOLO11s`와 다른 모델이며, 핵심 4개 모델 비교와 **별도 실험**으로 보관한다.

| 모델 | Val mAP50 | Val mAP50-95 | Test Precision | Test Recall | Test mAP50 | Test mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s | 0.6898 | 0.4189 | 0.7789 | 0.6668 | 0.7319 | 0.4515 |

- 보고서에는 YOLOv8s 75 Epoch, `imgsz=640`, Batch 16, SGD `lr0=0.01`, seed 42, 최적 가중치 Epoch 56으로 기록되어 있다.
- 학습에 Tesla T4, 해당 Test 평가에 CPU를 사용한 것으로 기록되어 있다.
- 이 실험에서는 원본 B ZIP의 Test 일부가 누락되어 다른 `_robust` ZIP의 Test 3,906장을 사용했다고 기술되어 있다. 다른 모델과 **이미지 장수가 같아도 파일·라벨까지 일치하는지는 검증해야 한다**.
- YOLOv8s 결과로 YOLO11s 성능을 대체하거나 합산하지 않는다.

## 5. 평가 정의와 모델 간 비교의 한계

1. **Test 데이터 동일성:** 모든 실험의 이미지 **파일명 목록 및 원본/정답 라벨**이 같은지 검증한다. 특히 `_robust` Test를 사용한 실험을 구분한다. YOLO11s에는 3,906장 Test 파일 목록과 SHA-256 목록 해시가 저장되어 있으나, 이는 다른 모델의 정답 라벨 일치까지 증명하지는 않는다.
2. **다른 모델의 Precision/Recall 정의:** Ultralytics 요약 P/R과 Faster R-CNN의 고정 confidence·IoU 방식은 다를 수 있다. 공정한 P/R 비교를 위해 공통 후처리 및 매칭 조건에서 재계산한다.
3. **mAP 구현 차이:** YOLO의 Ultralytics 평가와 Faster R-CNN의 TorchMetrics/COCO 방식 사이의 전처리, 점수 필터링, 최대 탐지 수 등을 검토한다. `mAP50-95`라는 이름만 같다고 수치가 완전히 동등하다고 가정하지 않는다.
4. **속도/FPS:** YOLO11s는 L4 GPU, YOLO11m은 T4, YOLOv8s는 CPU 평가, Faster R-CNN은 CUDA 평가 기록 등 환경이 다르다. **동일 장치·입력 크기·배치·워밍업·시간 집계 범위**에서 재측정하기 전에는 수치로 속도 우열을 단정하지 않는다.
5. **데이터셋 선택과 Test 재사용:** 1단계의 B 선택에 Test 수치가 이미 사용되었으므로 이 Test는 모델 개발 과정과 완전히 독립적인 미사용 데이터라고 보기 어렵다. 가능하다면 추가 외부 데이터셋에서 검증한다.
6. **표본 및 라벨 품질:** 킥보드 등 일부 객체의 정답 누락 가능성을 기존 보고서에서 언급했다. 단일 학습 시드 결과만으로 강한 일반화 주장을 하지 않는다.
7. **실제 보행 안전:** 탐지 지표는 보행 보조 기기의 사고 예방 효과나 실제 환경 안전성을 직접 검증한 결과가 아니다.

상세 프로토콜은 향후 정리할 `docs/EVALUATION_PROTOCOL.md`에서 다룬다.

## 6. 산출물 및 재현 경로

### 6.1 보관 정책

| 구분 | GitHub에 둘 자료 | 별도로 보관할 자료 |
|---|---|---|
| 데이터셋 | 클래스 정의, 데이터 분할·검증 기록, 전처리 코드 | 원본/가공 이미지·라벨 ZIP (이용 조건 확인 필요) |
| 학습 코드 | 실험별 `.ipynb`, `.py`, 하이퍼파라미터 기록 | 대용량 중간 체크포인트 |
| 모델 가중치 | 경로 설명 및 파일 메타데이터 | `best.pt`, `last.pt`, `best_weights.pth`, `checkpoint_last.pth` |
| 결과 | 성능 CSV/JSON, 학습·평가 그래프 등 공개 가능한 자료 | 원본 이미지가 포함된 예측 사례, 대용량 평가 패키지 |
| 보고서 | 공개 가능 범위가 확인된 분석 문서 | AI-Hub 원본 이미지가 포함된 보고서는 공유 허용 범위 검토 후 제한 공유 |

### 6.2 주요 실험 기록과 원본 자료

| 실험 | 결과 근거 | GitHub 권장 위치(정리 후) |
|---|---|---|
| A/YOLO11n | `A_10클래스_YOLO11n_실험결과보고서_그래프포함_최종.docx` | `results/dataset_selection/A/` |
| B/C/D·YOLO11n | 기존 `docs/EXPERIMENTS.md` 및 A~D 실험 결과표 | `results/dataset_selection/B/`, `C/`, `D/` |
| B/YOLO11n vs YOLO11s (Val) | `B_YOLO11n_vs_s_Val_overall.csv`, `B_YOLO11n_vs_s_Val_per_class.csv` | `results/comparison/` |
| B/YOLO11s (Test) | `B_YOLO11s_Test_20261208_134439_report_pack.zip`의 `test_metrics.json`, `test_per_class.csv`; 최종 보고서 | `results/YOLO11s/` |
| B/YOLO11m | `B_YOLO11m_결과보고서.docx` | `results/YOLO11m/` |
| B/Faster R-CNN | `FasterRCNN_F2_report_pack.zip`의 `test_metrics.json`, `validation_metrics.csv`, `training_log.csv`; 최종 보고서 | `results/FasterRCNN/` |
| B/YOLOv8s (추가 실험) | `B_YOLOv8s_결과보고서.docx` | `results/additional_models/YOLOv8s/` |

**중요:** 위 원본 파일명은 실험 근거 식별용이다. 모든 파일이 GitHub에 이미 올라가 있다는 뜻은 아니다. 필요할 때 공개 가능한 수치·이미지 없는 그래프만 선별하여 업로드한다.

### 6.3 기존 Colab 개인 경로 기록 (외부 공개 링크 아님)

```text
Team_Dataset/training_runs/E1_YOLO11s_B_75ep/
Team_Dataset/training_runs/B_YOLO11m_75ep/
Team_Dataset/training_runs/F2_FasterRCNN_BS4_AMP_640_1024/
```

공유 대상과 권한이 확정되지 않은 Google Drive URL은 문서에 임의로 넣지 않는다.

## 7. 최종 발표 전 검증 체크리스트

- [x] A/B/C/D 데이터셋 선정 과정 및 기존 Test 지표 기록
- [x] YOLO11n/YOLO11s/YOLO11m/Faster R-CNN의 B Test 결과 확보
- [x] YOLO11s Test 3,906장 평가 및 보고서 작성
- [x] Faster R-CNN 75 Epoch 최종 평가 및 보고서 작성
- [x] YOLO11m 결과 보고서 및 YOLOv8s 추가 실험 자료 확보
- [ ] **동일 Test 파일명·정답 라벨 여부 교차 검증**
- [ ] **YOLO와 Faster R-CNN의 공통 평가 설정으로 P/R 및 mAP 비교 검증**
- [ ] **같은 하드웨어에서 추론 시간·FPS와 모델 크기 비교**
- [ ] A/C/D의 실험 당시 학습 로그·증강 설정과 세부 결과표 GitHub 정리
- [ ] 교수님께 제공할 데이터·모델 가중치의 이용 권한과 Drive 공유 방식 확인
- [ ] `README.md`의 **YOLO11s Test 미완료 표시를 현재 결과(0.7365 / 0.4578)로 갱신**
- [ ] 공개 가능한 자료만 선별한 `results/` 및 발표용 `MODEL_COMPARISON.md` 최종화

---

**관련 문서:** [`프로젝트 메인`](../README.md) · [`데이터셋 구성`](DATASET.md) · `EVALUATION_PROTOCOL.md` (작성 예정) · `MODEL_COMPARISON.md` (작성 예정)
