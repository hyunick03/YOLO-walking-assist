# EDA — 데이터셋 탐색 및 전처리 검증

이 폴더는 **모델 성능 지표가 아닌 데이터셋 자체의 분석·검증 결과**를 보관합니다. 이미 GitHub에 이동한 파일은 지우거나 다시 올릴 필요 없습니다.

| 파일 | 목적 |
|---|---|
| `class_distribution.png`, `class_stats.csv` | 클래스 분포 |
| `bbox_size_distribution.png` | 객체 바운딩박스 크기 분포 |
| `group_class.csv`, `group_class_heatmap.png`, `group_image_counts.csv` | 원본 그룹별 데이터 분포 |
| `label_errors.csv` | 라벨 오류 검사 기록 |
| `occlusion_stats.csv` | 객체 가림 관련 통계 |
| `split_class_summary.csv` | 학습/검증/테스트 분할별 클래스 통계 |
| `split_index.csv` | 데이터 분할 재현용 인덱스; 삭제하지 않기 |

일부 자료는 원래 GitHub ZIP에서 확인한 파일명 기준입니다. 이 README는 분석 결과의 정상 여부나 수치를 새로 검증한 보고서가 아닙니다.

관련 코드: [`notebooks/data_preparation/`](../../notebooks/data_preparation/), [`notebooks/dataset_selection/`](../../notebooks/dataset_selection/).
