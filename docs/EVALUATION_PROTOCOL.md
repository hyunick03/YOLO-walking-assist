# 객체 탐지 모델 평가 기준 및 비교 프로토콜

> **프로젝트:** 시각장애인 보행 보조를 위한 객체 탐지 데이터셋 선정 및 모델 비교  
> **기록 기준일:** 2026-12-08  
> **핵심 비교:** B 데이터셋(6클래스) × YOLO11n · YOLO11s · YOLO11m · Faster R-CNN  
> **문서 목적:** 현재까지 수행한 평가의 **실제 조건**을 기록하고, 최종 발표 전에 필요한 **공통 조건 재검증 절차**를 정한다.

**중요:** 아래의 **「기존 수행·확인」은 현재 확보한 결과 파일에서 확인한 내용**이고, **「공통 재평가 권장안」은 앞으로 적용할 규칙**이다. 아직 실행하지 않은 측정이나 검증을 이미 완료한 것으로 기록하지 않는다.

관련 문서: [`DATASET.md`](DATASET.md) · [`EXPERIMENTS.md`](EXPERIMENTS.md) · [`MODEL_COMPARISON.md`](MODEL_COMPARISON.md) *(작성 예정)* · [`메인 README`](../README.md)

---

## 1. 평가의 두 단계

| 구분 | 비교 대상 | 목표 | 주의할 점 |
|---|---|---|---|
| **1단계: 데이터셋 선정** | YOLO11n으로 A·B·C·D 평가 | 데이터 구성 및 클래스 통합·추가 데이터의 영향 확인, B 선정 | A는 10클래스, B/C/D는 6클래스이므로 A와 B의 전체 mAP를 직접 순위화하지 않음 |
| **2단계: 모델 비교** | B 데이터셋의 YOLO11n·s·m, Faster R-CNN | 같은 6클래스에 대한 탐지 성능 및 계산 비용 비교 | 데이터·평가 구현·속도 측정 환경의 차이를 확인한 다음 결론 작성 |
| **추가 참고 실험** | B 데이터셋의 YOLOv8s | 별도 아키텍처 참고 실험 | **YOLOv8s는 YOLO11s와 다른 모델**이며 4개 핵심 모델의 기본 집계에 섞지 않음 |

A/B/C/D 선정 당시 Test 지표가 의사결정에 참고되었다는 기존 기록이 있다. 따라서 동일 Test 분할을 **개발 과정에서 완전히 사용되지 않은 독립 홀드아웃**이라고 표현하지 않는다. 새 환경에 대한 일반화 성능은 별도 외부 평가셋이 있으면 추가 검증한다.

## 2. 데이터셋 및 클래스 일치 조건

### 2.1 B 데이터셋의 보고된 규모

| Train | Validation | Test | 객체 클래스 수 |
|---:|---:|---:|---:|
| 10,000장 | 1,792장 | 3,906장 | 6개 |

| 의미 | Train | Validation | Test |
|---|---|---|---|
| 활용 | 가중치 학습 | 모델·최적 Epoch 선택 및 학습 중 성능 점검 | 선정된 체크포인트의 별도 성능 평가 |

단, 이번 프로젝트에서는 앞서 설명한 **B 선정 단계의 Test 참고 이력**을 함께 공개한다.

### 2.2 B의 클래스 순서와 ID

| 클래스 | YOLO ID | Faster R-CNN 객체 ID |
|---|---:|---:|
| `person` | 0 | 1 |
| `vehicle` | 1 | 2 |
| `two_wheeler` | 2 | 3 |
| `vertical_obstacle` | 3 | 4 |
| `bollard` | 4 | 5 |
| `movable_signage` | 5 | 6 |

Faster R-CNN은 **ID 0을 배경(background)**으로 사용하므로 객체는 1~6이고, 분류 헤드의 `num_classes=7`이다. 라벨 ID가 하나씩 어긋나면 지표의 의미가 완전히 달라질 수 있다.

### 2.3 같은 Test 세트인지 확인해야 하는 이유

보고서에 적힌 Test **3,906장**이라는 개수만으로 이미지와 정답이 동일하다고 증명할 수 없다. 일부 실험에서는 기존 B ZIP의 Test가 불완전하여 별도 `_robust` ZIP의 Test를 사용한 이력이 있다.

**최종 모델 간 비교 전 확인할 항목**

1. 모델별 평가에 사용한 **Test 파일명 목록**이 같은지 확인한다.
2. 같은 파일명에 대응하는 **이미지 내용과 정답 라벨**까지 일치하는지 확인한다(가능하면 SHA-256 해시 비교).
3. 클래스별 ID 및 XML→YOLO→Torchvision 변환 규칙과 좌표 체계를 확인한다.
4. 빈 라벨 이미지, 누락 라벨, 중복 라벨, 원본 이미지/증강 이미지 중복 여부를 확인한다.
5. `test_manifest.csv`에 `file_name`, `image_sha256`, `label_sha256`, `dataset_version` 등과 검사 일자를 기록한다. 이 파일은 **앞으로 만들 산출물**이다.

**현재 확보된 근거:** YOLO11s 평가 패키지의 `test_file_manifest.txt`와 `test_metrics.json`에는 3,906장의 Test 파일 목록 관련 기록 및 목록 해시(`a93d355d5cedbf2d47470d2b2704ad5fce4afdca5fb2eba0059a2ce0644cbf6a`)가 있다. Faster R-CNN 결과 패키지에는 `num_images=3906`이 기록되어 있으나, 동일한 형식의 전체 파일 목록은 포함되지 않았다. **완전한 교차 검증은 아직 미완료**다.

## 3. 평가 지표의 정의

### 3.1 IoU: 예측 위치와 정답 위치의 겹침

\[
\mathrm{IoU}=\frac{\operatorname{Area}(B_{pred}\cap B_{gt})}{\operatorname{Area}(B_{pred}\cup B_{gt})}
\]

IoU는 두 바운딩박스가 얼마나 겹치는지 나타낸다. **IoU 0.50**은 탐지를 정답으로 인정하는 한 가지 매칭 기준이며, **confidence 0.50**과 의미가 다르다.

### 3.2 Precision·Recall·F1

| 지표 | 정의 | 주로 확인하는 문제 |
|---|---|---|
| Precision | `TP / (TP + FP)` | 검출한 것 중 잘못된 탐지(오탐)가 많은가? |
| Recall | `TP / (TP + FN)` | 실제 객체를 얼마나 놓치는가? |
| F1 | `2 × Precision × Recall / (Precision + Recall)` | 고정된 측정 조건에서 Precision과 Recall의 균형 |

- **TP:** 올바른 클래스에 대해 정해진 IoU 조건을 충족한 일대일 매칭 예측
- **FP:** 정답 객체와 매칭되지 않은 예측, 또는 잘못된 클래스 예측
- **FN:** 올바르게 매칭된 예측이 없는 정답 객체
- 보행 보조 관점에서는 누락이 중요한 `two_wheeler`, `bollard`, `movable_signage`의 클래스별 Recall도 별도로 확인한다.

**주의:** Ultralytics에서 출력한 요약 Precision/Recall과, Faster R-CNN 평가 스크립트의 `confidence=0.25`, `IoU=0.50` 고정 매칭 P/R은 집계·임계값 방식이 다르다. **보고서에 값이 있어도 그대로 서로의 P/R·F1 우열을 판정하지 않는다.** 동일 조건 비교가 필요하면 두 모델군의 예측을 동일한 일대일 매칭·동일한 집계 방식으로 재계산한다.

### 3.3 AP·mAP·mAR

| 지표 | 해석 | 기존 파일에서의 위치 |
|---|---|---|
| **AP50** | 특정 클래스의 IoU 0.50 기준 Precision–Recall 곡선 면적 | 클래스별 결과 CSV |
| **mAP50** | 클래스별 AP50의 평균 | YOLO 요약 `mAP50`, Faster R-CNN `map_50` |
| **mAP50-95** | IoU 0.50~0.95를 0.05 간격으로 변화시킨 AP의 평균 | YOLO `mAP50-95`, Faster R-CNN `map` |
| **mAR100** | COCO 방식, 이미지별 최대 탐지 100개 기준 평균 Recall | Faster R-CNN `mar_100` |

**mAR100은 `confidence=0.25`에서의 Recall과 서로 다른 지표**이다. 또한 YOLO/COCO 계열의 mAP 구현은 평가 전처리·후처리·최대 탐지 개수·추론 출력에 따라 수치가 달라질 수 있다.

### 3.4 혼동행렬과 PR/F1 곡선

- **혼동행렬:** 정답 클래스와 예측 클래스 간 혼동·배경 누락을 확인한다. 행/열의 기준, 정규화 방향, `confidence`와 IoU 설정을 반드시 그림 설명에 적는다.
- **PR 곡선:** confidence가 변할 때 Precision과 Recall이 어떻게 교환되는지 보여준다. 클래스별 AP50 확인에 유용하다.
- **F1–Confidence 곡선:** 운영 시 선택할 confidence 임계값의 영향을 분석한다. 그래프의 최고점과 보고서의 고정 임계값 F1은 서로 다를 수 있다.
- **대표 예측 이미지:** 정성적 오류 설명용이다. 예시 6장만으로 전체 성능을 추론하지 않는다.

## 4. 현재 실제로 수행한 평가 조건과 결과

### 4.1 확보된 B Test 결과 (각 실험의 원본 보고값)

| 모델 | Test 이미지 | mAP50 | mAP50-95 | 보고된 P/R 방식 |
|---|---:|---:|---:|---|
| YOLO11n | 3,906장(기존 기록) | 0.6688 | 0.3953 | Ultralytics 요약값 |
| **YOLO11s** | **3,906장** | **0.7365** | **0.4578** | Ultralytics 요약값 |
| **YOLO11m** | **3,906장** | **0.7792** | **0.4971** | Ultralytics 요약값 |
| **Faster R-CNN** | **3,906장** | **0.7247** | **0.4057** | P/R은 고정 `conf=0.25`, 매칭 `IoU=0.50` |

이 표는 **실제 실험 결과의 기록**이며, 아직 공통 평가기에서 모든 모델을 다시 측정한 결과표는 아니다. YOLO11n은 후속 재평가 기록에 `mAP50=0.6671`, `mAP50-95=0.3963` 값도 있어 평가 실행과 버전을 구분해 관리한다.

### 4.2 YOLO11s 평가의 실제 기록

원본: `B_YOLO11s_Test_20261208_134439_report_pack.zip/test_metrics.json`

| 항목 | 기록값 |
|---|---|
| 최종 평가 가중치 | `E1_YOLO11s_B_75ep/weights/best.pt` |
| 분할 및 개수 | `test`, 3,906장, 6클래스 |
| 평가 프레임워크 | Ultralytics **8.4.230** / PyTorch **2.14.1+cu130** |
| 평가 장치 | NVIDIA **L4** |
| 이미지 크기 / 평가 Batch | `imgsz=640` / `batch=16` |
| Precision / Recall | **0.7776 / 0.6667** (Ultralytics 요약값) |
| mAP50 / mAP50-95 | **0.7365 / 0.4578** |
| 기록된 추론 시간 | **2.1885 ms/image** (`metrics.speed`의 inference 항목) |

`2.1885 ms/image`는 해당 **L4, Batch 16, Ultralytics 평가**의 추론 단계 시간 기록이다. 이미지 로딩부터 화면 출력까지 포함한 실제 보행 보조 처리 지연 시간이나 다른 모델과 동등한 FPS 측정이라고 해석하지 않는다.

### 4.3 Faster R-CNN 평가의 실제 기록

원본: `FasterRCNN_F2_report_pack.zip/FasterRCNN_F2_report_pack/test_metrics.json` 및 `experiment_config.json`

| 항목 | 기록값 |
|---|---|
| 모델 / 가중치 | Faster R-CNN ResNet50-FPN / `best_weights.pth` |
| 분할 및 개수 | `test`, **3,906장** (`is_full_split=true`) |
| 입력 리사이즈 | `min_size=640`, `max_size=1024` |
| 평가 Batch / 장치 | **2** / `cuda` (GPU 모델명은 이 JSON에 없음) |
| 평가 라이브러리 | TorchMetrics의 `MeanAveragePrecision`, COCO 방식 |
| mAP50 / mAP50-95 | **0.7247 / 0.4057** |
| mAR100 | **0.5242** |
| Precision / Recall / F1 | **0.4278 / 0.8549 / 0.5702** (`conf=0.25`, `IoU=0.50` 고정) |
| `inference_seconds_excluding_dataloader` | **133.4332초** |
| `throughput_images_per_second_excluding_dataloader` | **29.2731장/초** |

위 29.27장/초는 해당 코드가 데이터 로딩 시간을 제외하고 측정한 처리량이다. YOLO11s의 Ultralytics `inference ms/image`와 **측정 구간, Batch 및 장치가 다르므로 직접 FPS 순위로 비교하지 않는다.**

### 4.4 모델 선정 시점

학습 총 Epoch와 평가에 사용한 **best 체크포인트 Epoch**를 구별한다.

| 모델 | 전체 학습 | 확인된 best 기준 |
|---|---:|---|
| YOLO11n | 75 Epoch | 실험별 `best.pt` 기록 확인 필요 |
| YOLO11s | 75 Epoch | **Epoch 64** (`best.pt`, Val mAP50-95 기준) |
| YOLO11m | 75 Epoch | **Epoch 56** (`best.pt`, Val mAP50-95 기준) |
| Faster R-CNN | 75 Epoch | **Epoch 4** (`best_weights.pth`, Val mAP50-95 기준) |

최종 Test 평가는 학습이 끝나고 저장한 마지막 가중치가 아니라 해당 실험에서 선택한 최적 가중치로 진행했다.

## 5. 최종 발표 전 공통 재평가 권장안 (미실행)

이 절은 **앞으로 재평가할 때 지킬 기준**이며, 기존 실험이 이미 모두 이 조건을 충족했다는 뜻이 아니다.

### 5.1 정확도 지표 통일

1. 동일한 B Test 이미지·정답 **내용**을 확정하고 평가셋 버전을 기록한다.
2. 각 모델의 Val 기준 선택 체크포인트를 사용하며, Test 수치를 보고 체크포인트를 다시 고르지 않는다.
3. 이미지 크기·좌표 원복·정규화·NMS·confidence 하한·최대 탐지 수 등을 모델별로 명시한다.
4. 가능하면 모든 모델의 예측을 **동일한 COCO 호환 평가기**로 변환·재계산한다. 특히 IoU 0.50~0.95, `max_dets` 및 면적 범주 조건을 통일한다.
5. 같은 confidence **0.25**, 매칭 IoU **0.50**에서 클래스별·전체 **TP/FP/FN → P/R/F1**을 별도로 계산한다. 객체별 일대일 매칭과 중복 예측 처리를 동일하게 적용한다.
6. mAP, 고정 임계값 P/R/F1, 클래스별 AP, PR/F1 곡선, 오류 사례를 서로 다른 평가 산출물로 구분해 기록한다.
7. 동일 데이터라도 평가기·버전 차이가 남으면 **측정 환경 차이**를 표기한다. 차이가 해소되지 않으면 숫자만으로 성능 우열을 강하게 단정하지 않는다.

### 5.2 공통 추론 속도·FPS 측정

**추천 측정 조건(아직 실시하지 않음):**

| 항목 | 통일할 기준 |
|---|---|
| 장치 | 동일한 GPU 또는 CPU 모델, CUDA·드라이버 버전 기록 |
| 입력 | 동일한 원본 이미지 목록과 원본 해상도; 모델별 실제 내부 리사이즈는 별도 기록 |
| Batch | **1** (실시간 단일 카메라 사용 상황 중심); 대량 처리량 비교는 별도 실험 |
| 정밀도 | FP32 또는 FP16 등 모델별 사용 여부 명시; 같은 방식이 불가능하면 차이 표시 |
| 워밍업 | 사전에 정한 동일 규칙으로 워밍업 후 시간 측정 |
| 반복 | 같은 이미지/조건에서 여러 차례 측정하고 분포를 기록 |
| 측정 구간 | **모델 추론만**과 **전처리+추론+후처리**를 구분; 이미지 디스크 로딩·시각화는 별도 |
| GPU 비동기 실행 | 측정 시작·종료 시 GPU 동기화로 실제 작업 완료 반영 |
| 보고값 | 이미지당 평균·중앙값·95백분위 지연 시간(ms), FPS 및 장치·Batch |

권장 산식(단일 이미지 순차 처리 기준):

\[
\mathrm{FPS}=\frac{\text{평가한 이미지 수}}{\text{측정 구간 총 소요 시간(초)}}
\]

이 FPS는 계산 파이프라인의 처리량 지표로, 실제 기기의 **카메라 캡처·알림 생성·전달 지연**까지 검증한 값이 아니다.

## 6. 모델별 평가 산출물 및 GitHub 보관 위치

| 자료 | 권장 위치 | 비고 |
|---|---|---|
| YOLO11n Test 결과/그래프 | `results/YOLO11n/` | 1단계 A/C/D 결과와 B 모델 비교용 결과는 구분 |
| YOLO11s Test 결과 | `results/YOLO11s/` | `test_metrics.json`, `test_per_class.csv`, 학습·평가 그래프 |
| YOLO11m Test 결과 | `results/YOLO11m/` | 보고서 및 공개 가능한 수치·그래프 |
| Faster R-CNN Test 결과 | `results/FasterRCNN/` | `test_metrics.json`, `test_per_class.csv`, 혼동행렬 등 |
| 공통 비교 산출물(추후) | `results/comparison/` | 공통 평가 조건표·동일 Test 검증 기록·추론 속도 비교표 |
| 모델별 학습·평가 코드 | `notebooks/model_comparison/` | 원본/이어 학습본/최종 평가본을 명확히 구분 |
| 대용량 데이터·가중치 | **권한 제한된 Google Drive** | AI-Hub 이용 조건 확인 후 허용 범위에서 공유 |

**공개 주의:** 원본 보행 이미지가 들어 있는 예측 스크린샷, 이미지가 포함된 Word 보고서, 원본/가공 데이터셋 ZIP 등은 GitHub 공개 전에 AI-Hub 이용 조건·팀 공유 권한을 확인한다. 확인 전에는 GitHub에 수치·그래프만 선별해 올린다.

## 7. 검증 체크리스트 (2026-12-08 기준)

- [x] B 6클래스 정의 및 YOLO/Faster R-CNN ID 대응 관계 문서화
- [x] YOLO11n·YOLO11s·YOLO11m·Faster R-CNN 각각의 기존 Test 결과 기록 확보
- [x] YOLO11s 및 Faster R-CNN의 원본 평가 JSON 확인
- [x] YOLO11s Test 파일 목록 기록 보관
- [ ] **모든 모델의 Test 파일명·이미지 내용·정답 라벨 일치 증명**
- [ ] **공통 mAP 평가기 또는 평가 설정을 통일한 재평가**
- [ ] **모델 전체에 같은 고정 confidence·IoU를 적용한 P/R/F1 재산출**
- [ ] **동일 하드웨어·Batch·측정 구간으로 속도/FPS 평가**
- [ ] Test 재사용에 따른 해석 제한 및 라벨 누락 가능성 발표에 명시
- [ ] 최종 비교표와 모델 선택 결론을 `MODEL_COMPARISON.md`에 반영

## 8. 관련 근거와 참고 자료

### 프로젝트에서 확보한 자료

- `docs/DATASET.md`, `docs/EXPERIMENTS.md` — 데이터 구성, 학습 조건, 평가 수치 및 선정 근거
- `B_YOLO11s_Test_20261208_134439_report_pack.zip` — YOLO11s `test_metrics.json`, `test_per_class.csv`, `test_file_manifest.txt`, 그래프
- `FasterRCNN_F2_report_pack.zip` — Faster R-CNN `test_metrics.json`, `test_per_class.csv`, Validation 및 Train CSV, 그래프
- `B_YOLO11m_결과보고서.docx` — YOLO11m 학습·Val·Test 결과
- `B_YOLOv8s_결과보고서.docx` — 추가 YOLOv8s 평가 및 YOLO11n 재평가 기록

위 ZIP·보고서의 파일명은 자료 출처를 추적하기 위한 것으로, **모두 공개 GitHub에 이미 올라 있다는 의미는 아니다.**

### 외부 공식 문서 (평가 정의 참고)

- [Ultralytics Validation 문서](https://docs.ultralytics.com/modes/val) — YOLO `val()`의 지표·설정
- [Ultralytics 성능 지표 설명](https://docs.ultralytics.com/guides/yolo-performance-metrics/) — AP·mAP, P/R, 곡선, 평가 시간 항목
- [TorchMetrics MeanAveragePrecision 구현](https://github.com/Lightning-AI/torchmetrics/blob/master/src/torchmetrics/detection/mean_ap.py) — COCO 방식 mAP·mAR 및 클래스별 결과

---

**문서 사용 원칙:** 실험 당시 실제 측정값과 앞으로 수행할 공통 비교 절차를 구분한다. 최종 발표에서는 `mAP50-95`뿐 아니라 클래스별 누락, 평가 조건 차이, 계산 비용, 실제 현장 적용의 한계를 함께 설명한다.
