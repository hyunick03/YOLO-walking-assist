# Faster R-CNN — B 데이터셋 모델 비교

## 실험·평가

- Faster R-CNN ResNet50-FPN, **6개 객체 클래스 + background** (`num_classes=7`)
- B Train 10,000장 / Val 1,792장 / Test **3,906장**
- 학습 **75 Epoch**, Batch 4, AMP, SGD LR 0.005, 내부 리사이즈 min 640 / max 1024
- 최고 Validation mAP50-95는 **Epoch 4**, Test는 저장된 `best_weights.pth` 사용
- Test mAP50 **0.7247**, mAP50-95 **0.4057**, mAR100 **0.5242**
- 고정 임계값 `conf=0.25, IoU=0.50`의 Precision **0.4278**, Recall **0.8549**, F1 **0.5702**

**비교 시 주의:** 위 고정 임계값 P/R은 YOLO의 Ultralytics 기본 P/R과 직접 비교할 수 없습니다. Test 3,906장은 확인되었으나 YOLO11s와 동일 파일·동일 정답 라벨인지 완전한 교차 검증은 미완료입니다.

## 실제 결과 파일

- [`test_metrics.json`](test_metrics.json), [`test_per_class.csv`](test_per_class.csv)
- [`training_log.csv`](training_log.csv), [`validation_metrics.csv`](validation_metrics.csv), [`validation_per_class.csv`](validation_per_class.csv)
- [`experiment_config.json`](experiment_config.json), [`stage1_summary.json`](stage1_summary.json)
- [`test_confusion_matrix_counts.csv`](test_confusion_matrix_counts.csv), [`test_f1_threshold_curve.csv`](test_f1_threshold_curve.csv)
- [`figures/`](figures/) — 실제 학습/검증/Test 데이터 기반 그래프

원본 수집 파일: `FasterRCNN_F2_report_pack.zip`. 여기에는 **예측 결과 이미지 6장 및 큰 PR 점 좌표 CSV**는 포함하지 않았습니다. 발표용 예측 이미지는 권리 확인 후 별도로 공유하세요. `best_weights.pth`는 Google Drive에 보관합니다.
