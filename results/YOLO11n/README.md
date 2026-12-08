# YOLO11n B — 기준선 실험 원본

- 6클래스 B 데이터셋, **75 Epoch** 학습.
- `training/results.csv`: Epoch별 Train/Validation 수치 (75행). 최적 Val mAP50-95는 Epoch **65**, 약 **0.36789**.
- `training/args.yaml`: 실제 실험 설정 (당시 실행 절대경로 포함).
- `training/results.png`: 원본 학습 곡선.
- `eval_val/`: 학습 중 생성한 Validation 곡선과 혼동행렬(명시적인 독립 재평가 폴더가 아닌 학습 루트에서 가져온 그림).
- `eval_test/`: `test_evaluation/`에서 가져온 원본 Test PR/F1/혼동행렬.
- `B_test_class_metrics.csv`: Test 6클래스의 원본 P/R/mAP. **클래스별 mAP의 평균**으로 Test mAP50 **0.6688**, mAP50-95 **0.3953**을 확인할 수 있음.

주의: YOLO11n의 다른 재평가에서 mAP50 0.6671, mAP50-95 0.3963도 기록되어 있으므로 실험 출처를 섞어 적지 않습니다. Test 전체 평가 메타데이터(파일명 해시 등)는 별도 확인이 필요합니다.

이 폴더는 `dataset_selection/B/`의 B 실험과 **동일한 기본 YOLO11n 결과를 가리킵니다.** 불필요한 중복 복사를 피하기 위해 원본 성능 파일은 이 폴더에만 둡니다.
