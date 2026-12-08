# YOLO11m B — 원본 평가 그래프 보완

기존 팀원 결과 보고서 기준: 6클래스 B 75 Epoch, Val best Epoch 56. Test Precision **0.8043**, Recall **0.7043**, mAP50 **0.7792**, mAP50-95 **0.4971**.

이번 추가 자료에는 다음이 있습니다.

- `training/args.yaml`: 원본 학습 인자.
- `training/B_YOLO11m_실행조건.json`: 실행 조건 기록.
- `training/results.png`: Epoch별 학습 곡선 이미지.
- `eval_val/`: Val 혼동행렬 및 PR/F1 곡선.
- `eval_test/`: Test 혼동행렬 및 PR/F1 곡선.

**`results.csv`는 원본 ZIP에 없어서 아직 미확보입니다.** `training/results.png`를 원본 CSV로 역산한 것처럼 설명하거나 CSV 수치를 새로 만들지 않습니다. 원본 Test 전체 수치·클래스별 표는 팀원 보고서와 기존 `reported_metrics.csv`에 기록되어 있습니다.
