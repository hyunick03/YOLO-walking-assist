# 추가 실험 — YOLOv8s B

YOLOv8s는 **YOLO11s와 다른 모델**이며, 핵심 4모델 비교와 구분하는 추가 실험입니다.

기존 팀원 보고서 기준: Test mAP50 **0.7319**, mAP50-95 **0.4515** (6클래스, 3,906장, 75 Epoch).

이번 추가 자료:
- `training/results.csv`, `training/args.yaml`, `training/results.png`: 75 Epoch 학습 원본.
- `eval_val/`: Val 혼동행렬 및 PR/F1 곡선.
- `eval_test/`: Test 혼동행렬 및 PR/F1 곡선.

원본 `results.csv` 최고 Validation mAP50-95는 **Epoch 56 약 0.41909**. Test 결과 표(`reported_metrics.csv`)는 팀원 보고서에서 가져온 별도 요약 기록이며 원본 Test 지표 CSV는 이번 ZIP에 없습니다.
