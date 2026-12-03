# 데이터셋 설명

## 출처

- 정식 명칭: **인도(人道) 보행 영상** (AI-Hub, 데이터셋 번호 189)
- 데이터 출처: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=189
- 사용 목적: 보행 환경의 객체 탐지 및 시각장애인 보행 보조 연구

## 주요 작업

1. AI-Hub 원시 이미지/XML 바운딩박스 어노테이션 확인
2. 대상 클래스 필터링 및 YOLO 정규화 바운딩박스 형식으로 변환
3. Train 10,000 / Val 1,792 / Test 3,906으로 분할
4. 초기 10클래스 데이터 A 구성 후, 객체 그룹을 묶어 6클래스 B 구성
5. 추가 실험 C/D는 Train만 확대하고 Val/Test는 동일하게 사용

## 6클래스 라벨

```yaml
names:
  0: person
  1: vehicle
  2: two_wheeler
  3: vertical_obstacle
  4: bollard
  5: movable_signage
```

## 실험별 분할

| 실험 | 클래스 수 | Train | Val | Test | 추가 내용 |
|---|---:|---:|---:|---:|---|
| A | 10 | 10,000 | 1,792 | 3,906 | 최초 기준 |
| B | 6 | 10,000 | 1,792 | 3,906 | 클래스 통합 |
| C | 6 | 10,500 | 1,792 | 3,906 | 킥보드 500장 |
| D | 6 | 11,500 | 1,792 | 3,906 | C + 광도 증강 1,000장 |

## 로컬 데이터 디렉터리 예시

```text
YOLO_dataset_6class/
├── data.yaml
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

이 디렉터리는 **GitHub에 올리지 않습니다.** 라이선스가 허용된 데이터만 개인 Drive 또는 학교의 접근 제한된 저장소에서 관리합니다. 저작권·데이터 취득 과정에 따라 원본뿐 아니라 가공 이미지·라벨의 외부 제공도 제한될 수 있습니다.

## 재현 시 주의

- `scripts/build_yolo_hardlink_dataset.py`는 원본 실험 PC의 Windows 경로 및 선행 생성물에 의존합니다. 바로 실행되는 범용 데이터 다운로드 스크립트가 아닙니다.
- `notebooks/01_AIHub_EDA_and_preprocessing.ipynb`도 원본 파일과 특정 로컬 폴더 구조를 전제로 합니다. 경로와 입력 형식을 맞춰서 실행하세요.
- 학습 데이터 파일 전체를 공개하지 않아도 데이터 출처·개수·클래스 정의·변환 코드·평가 지표를 통해 방법을 설명할 수 있습니다.
