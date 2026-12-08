# Data preparation — 원본 조사 및 전처리

이 폴더는 AI-Hub 원본 이미지·XML을 조사하고, 객체 탐지 학습에 사용할 YOLO 형식 데이터셋과 기초 분석 결과를 준비한 과정을 보관합니다.

## 보유 노트북

| 파일 | 주요 내용 | 비고 |
|---|---|---|
| [`01_AIHub_EDA_and_preprocessing.ipynb`](01_AIHub_EDA_and_preprocessing.ipynb) | 이미지·XML 검색, XML의 객체 정보 확인, YOLO 형식 변환, 클래스·그룹 통계, 이미지·라벨 검수, 데이터 분할, 밝기 기반 시간대 추정 | **기존 로컬 환경 기록** |

이 노트북에는 `C:\빅분실`, `C:\YOLO_preprocessed`, `C:\YOLO_dataset_linked`와 같은 **원래 작업 환경의 Windows 경로**가 들어 있습니다. 교수님 또는 팀원이 재현할 때는 경로를 현재 데이터 위치로 변경해야 합니다.

## 작업 흐름

1. 원본 이미지와 XML 파일의 구성 및 객체 어노테이션 조사
2. 원본 라벨을 YOLO 학습 형식으로 변환하고 파일 목록·통계 생성
3. 클래스 및 수량, 그룹별 편차, 라벨 누락·이상 등을 확인
4. Train/Val/Test 분할과 분할 클래스 분포 검토
5. 일부 밝기 특징을 이용한 시간대 추정 등 추가 EDA 수행
6. 결과 CSV·그림을 `../../results/EDA/`에 보관

## 재실행 시 주의사항

- 원본과 가공 데이터셋의 경로가 정확한지 먼저 확인하세요. 전처리 셀은 **파일 생성·수정·복사** 작업을 수행할 수 있습니다.
- 밝기로 추정한 주야간 구분은 규칙 기반 추정치이며, 원본 데이터의 확정 라벨로 취급하지 마세요.
- 이 노트북만으로 B/C/D 구성이 모두 완성되는 것은 아닙니다. A→B 6클래스 변환과 C/D 추가 데이터 제작 기록은 [`../dataset_selection/MLproject.ipynb`](../dataset_selection/MLproject.ipynb)를 참고하세요.
- 데이터 원본은 GitHub에 업로드하지 않고, 공유 가능한 범위를 확인한 뒤 접근 제한된 Google Drive에서 제공합니다.

## 관련 문서

- [A/B/C/D 데이터셋 선정 과정](../dataset_selection/README.md)
- [데이터셋 상세 설명](../../docs/DATASET.md)
- [10클래스 설정](../../config/data_10.yaml) · [6클래스 설정](../../config/data_6.yaml)
- [EDA 결과 폴더](../../results/EDA/)
