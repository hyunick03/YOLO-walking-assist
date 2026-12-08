# Archive — 이전 버전 및 실험 기록 보관

이 폴더에는 **현재 권장 실행본이 아닌 초기 버전·중복본·참고 코드**를 삭제하지 않고 보관합니다. 이전 실험에서 어떤 설정을 사용했는지 추적하기 위한 기록이며, 교수님이 실행할 대표 노트북은 상위 단계별 폴더에 있습니다.

## 보관 대상

| 파일 | 보관 이유 | 현재 대표 파일 |
|---|---|---|
| `04_FasterRCNN_B_original_team_notebook.ipynb` | Faster R-CNN 초기 시험 및 설정 비교용 | [`../model_comparison/FasterRCNN_B_F2_AMP_BS4.ipynb`](../model_comparison/FasterRCNN_B_F2_AMP_BS4.ipynb) |
| `05_FasterRCNN_B_F2_AMP_BS4_resume.ipynb` | 이어 학습 실행 설정 차이가 있는 버전 | [`../model_comparison/FasterRCNN_B_F2_AMP_BS4.ipynb`](../model_comparison/FasterRCNN_B_F2_AMP_BS4.ipynb) |
| `B_YOLO11s.ipynb` | `02_YOLO11s_B_resume_training.ipynb`와 코드 셀 중복 | [`../model_comparison/02_YOLO11s_B_resume_training.ipynb`](../model_comparison/02_YOLO11s_B_resume_training.ipynb) |

이 목록은 앞서 전달받은 노트북 ZIP의 코드 셀 비교에 근거한 **정리 권장 위치**입니다. 실제로 옮긴 후 GitHub의 파일 목록과 대조하세요.

## 관리 원칙

1. 신규 실험을 재현하거나 발표하기 위한 **대표 노트북은 상위 단계 폴더**에 둡니다.
2. 이 폴더에 있는 파일은 무분별하게 재실행하지 않습니다. 기존 학습 가중치를 덮어쓸 수 있는 학습 셀이 포함되어 있을 수 있습니다.
3. 새 노트북을 이곳으로 이동할 때는 어떤 파일을 대신 사용하는지 이 README에 기록합니다.
4. 원본 노트북을 별도로 백업한 뒤 GitHub용 사본에서 출력 이미지만 제거할 수 있습니다. **코드 내용이 다른 버전을 중복이라고 단정해 삭제하지 않습니다.**

프로젝트 안내: [`../README.md`](../README.md)
