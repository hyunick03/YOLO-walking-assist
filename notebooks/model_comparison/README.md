# Model comparison — B 데이터셋 모델 학습·평가

이 폴더에는 **B 6클래스 데이터셋**에 대해 수행한 YOLO11n, YOLO11s, YOLO11m 및 Faster R-CNN의 학습·Validation·Test 평가 노트북을 모읍니다. 현재 제공된 자료를 기준으로 아래 목록을 정리했으며, 팀원이 아직 전달하지 않은 파일은 **미제출**로 표시합니다.

## 현재 코드 파일과 역할

| 노트북 | 용도 | 상태 |
|---|---|---|
| [`02_YOLO11s_B_resume_training.ipynb`](02_YOLO11s_B_resume_training.ipynb) | B 6클래스 ZIP 준비, YOLO11s 학습 및 `last.pt`에서 이어 학습 | 확보 |
| [`03_YOLO11n_vs_s_B_validation.ipynb`](03_YOLO11n_vs_s_B_validation.ipynb) | B의 YOLO11n 기준선 재평가, YOLO11s 학습·Validation 비교표 생성 | 확보 |
| [`YOLO11s_B_test_evaluation.ipynb`](YOLO11s_B_test_evaluation.ipynb) | 학습된 YOLO11s `best.pt`로 B 전체 Test 평가, 그래프·CSV·예측 이미지 생성 | 확보 |
| [`FasterRCNN_B_F2_AMP_BS4.ipynb`](FasterRCNN_B_F2_AMP_BS4.ipynb) | Faster R-CNN ResNet50-FPN 학습 및 체크포인트 저장 | 확보 |
| [`FasterRCNN_B_evaluation.ipynb`](FasterRCNN_B_evaluation.ipynb) | 저장된 Faster R-CNN 가중치로 Validation 기록 정리 및 Test 평가 | 확보 |
| `YOLO11m_B.ipynb` | B 기반 YOLO11m 학습 코드 | **팀원 제공 대기 — 아직 파일 없음** |

**YOLO11n의 초기 A 실험과 B 가중치 확인·평가 기록**은 [`../dataset_selection/YOLOn_Project.ipynb`](../dataset_selection/YOLOn_Project.ipynb)에 포함됩니다. B의 YOLO11n 결과 확인 및 YOLO11s와의 Validation 비교는 위 03번 노트북에도 들어 있습니다. **독립된 최종 `YOLO11n_B_train.ipynb` 파일이 현재 목록에 있다고 가정하지 마세요.**

## 모델별 주요 산출물

| 모델 | 학습 결과 경로·형식(기존 실험 기록) | 평가에 필요한 파일 |
|---|---|---|
| YOLO11n | B 기준선 저장본 (`B_YOLO11n_75ep.zip` 등) | `best.pt`, B 6클래스 Val/Test |
| YOLO11s | `Team_Dataset/training_runs/E1_YOLO11s_B_75ep/` | `weights/best.pt`, B Test 3,906장 |
| YOLO11m | B 실험 보고서와 학습 산출물 보유, 학습 노트북 별도 수령 예정 | `best.pt`, 설정 기록 |
| Faster R-CNN | `Team_Dataset/training_runs/F2_FasterRCNN_BS4_AMP_640_1024/` | `best_weights.pth`, `validation_metrics.csv`, B Test |

표의 경로는 **Google Drive 안의 기존 실험 폴더 예시**입니다. GitHub 저장소 내 상대경로가 아니며, 접근 권한과 실제 압축 해제 폴더를 확인해야 합니다.

## 평가 작업 순서 (재학습 없이 가능)

1. B 데이터셋에 Train/Val/Test가 구분되어 있고, 클래스 순서가 `person`, `vehicle`, `two_wheeler`, `vertical_obstacle`, `bollard`, `movable_signage`인지 확인합니다.
2. 모델별 저장된 **최적 가중치**를 불러옵니다. YOLO는 `best.pt`, Faster R-CNN은 `best_weights.pth`를 사용합니다.
3. YOLO11s는 `YOLO11s_B_test_evaluation.ipynb`로 Test 평가를 실행합니다. 이 노트북은 **Test 3,906장 확인**과 `split="test"`를 사용합니다.
4. Faster R-CNN은 `FasterRCNN_B_evaluation.ipynb`로 학습 로그·Validation 그래프를 정리한 후 Test 평가를 실행합니다. **Test가 탐지되지 않으면 Val 평가로 바뀔 수 있으므로 `split` 출력값을 꼭 확인**해야 합니다.
5. 결과로 얻은 전체·클래스별 성능 CSV/JSON, 혼동행렬, PR/F1 곡선, 예측 예시를 `../../results/`의 모델별 폴더에 저장합니다. 대용량 가중치와 데이터 ZIP은 별도 Drive에 보관합니다.

> **중요:** 단순히 노트북 파일을 열었다고 해서 모든 셀을 다시 실행할 필요는 없습니다. 완료한 학습은 보존하고, 평가가 필요할 때 해당 평가 노트북만 실행하세요.

## 비교 결과 해석 시 주의

- YOLO의 Precision/Recall 요약과 Faster R-CNN의 **confidence=0.25, IoU=0.50 고정 매칭** Precision/Recall은 정의·임계값이 다를 수 있어 그대로 순위를 매기지 않습니다.
- 학습 방식이 서로 다르므로 학습 Epoch·Batch만으로 계산 비용을 동일하게 볼 수 없습니다.
- 동일한 **B Test 이미지/라벨 파일 목록**, 6개 클래스 매핑, 입력 조건, 평가 방식 및 GPU 환경을 검증한 뒤 최종 순위를 확정해야 합니다.
- Faster R-CNN 평가 코드의 `throughput_images_per_second_excluding_dataloader`는 데이터 로딩 시간을 제외한 처리량으로, 조건이 다른 YOLO FPS와 바로 비교할 수 없습니다.
- 과거 데이터셋 선정 단계에서 Test 결과를 참고한 기록이 있으므로 이 Test를 엄밀한 의미의 완전 미사용 홀드아웃이라고 설명하지 않습니다.

## 관련 자료

- [평가 기준](../../docs/EVALUATION_PROTOCOL.md)
- [모델 비교표 및 한계](../../docs/MODEL_COMPARISON.md)
- [실험 설정과 결과](../../docs/EXPERIMENTS.md)
- [YOLO11n 결과](../../results/YOLO11n/) · [YOLO11s 결과](../../results/YOLO11s/) · [YOLO11m 결과](../../results/YOLO11m/) · [Faster R-CNN 결과](../../results/FasterRCNN/)
- [데이터셋 선택 단계](../dataset_selection/README.md)
