# Results — 최종 발표용 실험 결과

2026-12-09 업데이트. **이 폴더는 기존 `results/`에 새 자료를 병합**하는 방식으로 사용합니다. 이 추가 ZIP은 이전에 업로드한 EDA CSV/PNG와 이미 정리한 YOLO11s·Faster R-CNN 결과 파일을 포함하지 않으며, 기존 파일을 삭제하면 안 됩니다.

## 실험 흐름

1. **데이터셋 선정:** YOLO11n으로 A(10개 클래스), B·C·D(6개 클래스)를 실험하고 B를 후속 모델 비교에 사용했습니다.
2. **기본 모델 비교:** B를 대상으로 YOLO11n, YOLO11s, YOLO11m, Faster R-CNN의 Test 결과를 비교합니다.
3. **추가 모델:** YOLOv8s는 YOLO11s와 다른 모델이므로 별도 폴더로 관리합니다.

| 위치 | 자료 현황 |
|---|---|
| `EDA/` | **기존 파일 유지** — 데이터 통계·분할 검증 |
| `dataset_selection/A/` | A 보고서 확보, 원본 Epoch별 CSV는 아직 미확보 |
| `dataset_selection/B/` | B 데이터셋 선정 자료; YOLO11n 학습·Test 그래프는 `YOLO11n/`에 보관 |
| `dataset_selection/C/` | **추가 완료:** C 원본 `results.csv`, `args.yaml`, Val/Test 그래프, 요약 CSV |
| `dataset_selection/D/` | **추가 완료:** D 원본 `results.csv`, 경로 익명화 설정, Val/Test 그래프, 요약 CSV |
| `YOLO11n/` | **추가 완료:** B 원본 학습 CSV·설정·Test 클래스 지표와 그래프 |
| `YOLO11s/` | **기존 파일 유지** — Test CSV/JSON 및 그래프 (이번 ZIP과 중복) |
| `YOLO11m/` | **추가 완료:** 학습 설정·`results.png`, Val/Test 평가 그래프. **`results.csv`는 미확보** |
| `FasterRCNN/` | **기존 파일 유지** — Train 로그, Val/Test 평가 지표와 그래프 (이번 ZIP과 중복) |
| `additional_models/YOLOv8s/` | **추가 완료:** YOLOv8s `results.csv`, 설정, Val/Test 그래프 |
| `comparison/` | **기존 파일 유지** — 기존 YOLO11n/s Val 비교 CSV와 4모델 보고값 표 |

## 현재 보고된 B 모델 Test mAP

| 모델 | mAP50 | mAP50-95 | 상태 |
|---|---:|---:|---|
| YOLO11n | 0.6688 | 0.3953 | 이번 B Test 클래스 CSV 평균으로 기존 보고값 재확인 |
| YOLO11s | 0.7365 | 0.4578 | 기존 Test 평가 결과 ZIP 확인 |
| YOLO11m | 0.7792 | 0.4971 | 팀원 보고서 기준, Test 곡선 이미지 이번에 확보 |
| Faster R-CNN | 0.7247 | 0.4057 | 기존 Test 평가 JSON 기준 |

**주의:** 서로 다른 실행·평가 도구·Test 자료 출처가 완전히 동일한지 아직 교차 확인하지 않았습니다. 위 값은 개별 실험의 기록값이며 엄밀한 공통 벤치마크 확정 순위가 아닙니다. A는 10클래스라 B/C/D와 전체 mAP를 직접 순위 비교하지 않습니다. YOLO 기본 P/R과 Faster R-CNN의 고정 임계값 P/R도 직접 비교하지 않습니다.

## 발표 전 남은 작업

- [ ] A 10클래스 실험의 원본 `results.csv`, `args.yaml`, 원본 평가 그래프 확보
- [ ] YOLO11m Epoch별 `results.csv` 확보 (이번 추가 ZIP에는 없음)
- [ ] 4개 핵심 모델이 **같은 Test 이미지·정답 라벨**을 사용했는지 파일명 및 해시로 검증
- [ ] 공통 GPU·배치·입력 조건의 FPS/지연 시간 측정
- [ ] 보고서 안 실제 보행 이미지의 외부 공유 가능 범위 확인

원본 사진·데이터셋·모델 가중치는 GitHub에 업로드하지 않고, 허용된 범위 내에서 Google Drive로 별도 공유합니다. `args.yaml`의 당시 Windows/Colab 절대경로는 교수님 환경에서 바로 사용할 수 있는 경로가 아니므로 변경해야 합니다.
