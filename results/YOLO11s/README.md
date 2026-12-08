# YOLO11s — B 데이터셋 Test 평가 결과

## 실험·평가

- B 6클래스, Train 10,000 / Val 1,792 / Test **3,906장**
- 학습 **75 Epoch**, Validation 최적 **64 Epoch**의 `best.pt` 사용
- Test 평가: **NVIDIA L4**, `imgsz=640`, `batch=16`, Ultralytics **8.4.230**
- Test: Precision **0.7776**, Recall **0.6667**, mAP50 **0.7365**, mAP50-95 **0.4578**
- 클래스별 Test mAP50-95 최고: **vehicle 0.6578**, 최저: **two_wheeler 0.4015**

이 Precision/Recall은 **Ultralytics 요약값**이며 Faster R-CNN의 `conf=0.25, IoU=0.5` 고정 P/R과 직접 비교하지 않습니다.

## 실제 수치·그림

- [`test_metrics.json`](test_metrics.json) — 전체 Test 성능·환경·파일명 목록 해시
- [`test_per_class.csv`](test_per_class.csv) — 클래스별 평가
- [`train_results.csv`](train_results.csv), [`train_args.yaml`](train_args.yaml) — 학습 기록
- [`figures/`](figures/) — 학습 곡선·혼동행렬·PR/F1 곡선 (**보행 영상 예측 이미지 제외**)

원본 수집 파일: `B_YOLO11s_Test_20261208_134439_report_pack.zip`. `test_file_manifest.txt`는 데이터 일치 검증용으로 별도 원본 보관을 권장합니다. 학습 가중치와 원본 Test 이미지는 GitHub에 올리지 않습니다.

표의 `speed_ms_per_image.inference`는 **L4, Batch 16** 평가 내부 측정값이므로, 다른 모델의 FPS와 그대로 비교할 수 없습니다.
