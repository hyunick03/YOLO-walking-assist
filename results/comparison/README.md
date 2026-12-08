# 모델 성능 비교 — B 6클래스

## 핵심 4개 모델의 기존 보고값

원본 기록 출처를 표시한 [`B_4models_reported_metrics.csv`](B_4models_reported_metrics.csv)를 사용하세요.

| 모델 | Test mAP50 | Test mAP50-95 |
|---|---:|---:|
| YOLO11n | 0.6688 | 0.3953 |
| YOLO11s | 0.7365 | 0.4578 |
| YOLO11m | 0.7792 | 0.4971 |
| Faster R-CNN | 0.7247 | 0.4057 |

기존 기록 기준 mAP50-95는 **YOLO11m이 가장 높습니다.** 단, 각 모델이 동일 Test 파일과 동일 정답·평가기를 사용했는지 추가 검증이 필요합니다. 데이터셋 선정 단계에서 Test 점수를 참고한 이력도 고려해야 합니다.

- **Precision/Recall 비교:** YOLO의 요약 값과 Faster R-CNN의 고정 임계값 결과는 직접 비교하지 않기.
- **속도 비교:** 각 모델의 GPU/Batch/측정 범위가 달라 기존 수치만으로 FPS 순위 확정하지 않기.
- **추가 YOLOv8s:** [`../additional_models/YOLOv8s/`](../additional_models/YOLOv8s/)에서 별도 관리하기.
- 기존 GitHub에 올린 `B_YOLO11n_vs_s_Val_overall.csv`, `B_YOLO11n_vs_s_Val_per_class.csv`는 **그대로 이 폴더에 유지**하기.

관련 분석: [`docs/MODEL_COMPARISON.md`](../../docs/MODEL_COMPARISON.md) · [`docs/EVALUATION_PROTOCOL.md`](../../docs/EVALUATION_PROTOCOL.md).

## 아직 필요한 비교 자료

- [ ] 같은 Test 목록 및 GT 라벨 해시 비교
- [ ] 동일 GPU에서 모든 모델 Batch 1 FPS / 중앙값·95백분위 추론 지연
- [ ] 모델 크기, 파라미터 수, 클래스별 고정 조건 Recall
