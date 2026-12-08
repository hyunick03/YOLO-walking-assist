# D — YOLO11n, C + 광도 증강 1,000장

- Train **11,500** / Val **1,792** / Test **3,906**장 (실행조건 JSON 기준), 6클래스, 75 Epoch.
- 원본 `results.csv`의 최고 Validation mAP50-95는 **Epoch 65 약 0.36461**.
- `D_전체지표.csv`의 Test mAP50 **0.6655**, mAP50-95 **0.3936**, Precision **0.7387**, Recall **0.5935**.
- 실행조건 JSON에는 **Epoch 1–71 Tesla T4 / Epoch 72–75 로컬 RTX 4050 Laptop GPU**로 기재됨.

## 파일

- 루트의 `D_결과표.csv`, `D_전체지표.csv`, `D_클래스별지표.csv`, `D_실행조건.json`: 기존 실행 결과 요약.
- `training/results.csv`, `training/results.png`: 원본 학습 기록.
- `training/args_public.yaml`: 원본 `args.yaml`의 로컬 Windows 사용자 경로 등 실행 경로 **4개 필드만 가린 공개용 사본**. 원본 args.yaml은 로컬/Drive에서 보관하세요.
- `eval_val/`, `eval_test/`: 혼동행렬 및 PR/F1 곡선.

원본 모델/이미지는 포함하지 않았습니다.
