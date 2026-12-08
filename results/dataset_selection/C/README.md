# C — YOLO11n, B + 킥보드 500장

- Train **10,500** / Val **1,792** / Test **3,906**장 (실행조건 JSON 기준), 6클래스, 75 Epoch.
- 원본 `results.csv`의 최고 Validation mAP50-95는 **Epoch 65 약 0.36711**.
- `C_전체지표.csv`의 Test mAP50 **0.6665**, mAP50-95 **0.3943**, Precision **0.7307**, Recall **0.5966**.

## 파일

- 루트의 `C_결과표.csv`, `C_전체지표.csv`, `C_클래스별지표.csv`, `C_실행조건.json`: 기존 실행 결과 요약.
- `training/results.csv`, `training/args.yaml`, `training/results.png`: 75 Epoch 원본 학습 기록.
- `eval_val/`, `eval_test/`: 각각 Val/Test에서 생성된 혼동행렬, PR/F1 및 P/R 곡선.

이 폴더에는 모델 가중치와 보행 원본 사진은 넣지 않았습니다.
