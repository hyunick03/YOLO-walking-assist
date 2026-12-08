# YOLO11n A (10클래스) — 학습 로그 원본

이 폴더는 A 데이터셋(10개 클래스)에 대한 YOLO11n 학습 기록을 보관합니다.

- `results.csv`: 사용자가 제공한 원본 학습 로그(변경 없이 복사), Epoch 1~75 총 75개 기록
- `val_map_by_epoch.png`: Epoch별 Validation mAP50 및 mAP50-95
- `train_val_loss_by_epoch.png`: Epoch별 Train/Validation Box·Class Loss

## CSV에서 확인된 수치

| 항목 | 수치 |
|---|---:|
| 완료 Epoch | 75 |
| 마지막 Validation Precision | 0.67624 |
| 마지막 Validation Recall | 0.51863 |
| 마지막 Validation mAP50 | 0.57651 |
| 마지막 Validation mAP50-95 | 0.33800 |
| 최고 Validation mAP50-95 | 0.33800 (75 Epoch) |

**주의:** CSV에 있는 지표는 Validation 기록이며 Test 지표가 아닙니다. Test 성능은 별도 A 실험 보고서를 참고하세요. 이 자료는 A 데이터셋 선정 실험에 해당하므로 B 데이터셋 6클래스 모델 비교 결과와 구분해서 해석해야 합니다.
