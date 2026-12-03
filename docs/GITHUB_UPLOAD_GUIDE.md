# Colab 노트북과 실험 결과를 GitHub에 올리는 방법

## 가장 쉬운 방법 A: GitHub 웹에서 업로드

1. GitHub에서 새 리포지터리(또는 기존 팀 리포지터리)를 엽니다.
2. `Add file` → `Upload files`를 누릅니다.
3. 이 패키지를 압축 해제한 뒤, **폴더 구조를 유지해** `README.md`, `.gitignore`, `requirements.txt`, `notebooks/`, `scripts/`, `results/`, `docs/`, `data/` 내 허용된 파일을 업로드합니다.
4. 커밋 메시지를 `docs: add preprocessing, YOLO and Faster R-CNN experiment records` 등으로 입력하고 Commit합니다.
5. 팀 리포지터리라면 기본 브랜치에 바로 업로드하기보다 별도 브랜치에서 Pull Request로 리뷰받는 방법도 좋습니다.

GitHub 웹 파일 업로드는 파일당 25MiB 제한이 있습니다. 원본 데이터, ZIP, 모델 체크포인트는 올리지 않습니다.

## 방법 B: Google Colab에서 코드 바로 저장

1. Colab에서 GitHub에 올릴 노트북을 엽니다.
2. `파일(File) → GitHub에 사본 저장(Save a copy in GitHub)`를 선택합니다.
3. 처음이라면 GitHub 로그인/권한 허용을 진행합니다.
4. 팀 리포지터리와 **올바른 브랜치**를 선택합니다.
5. 파일명을 예를 들어 `notebooks/05_FasterRCNN_B_F2_AMP_BS4_resume.ipynb`로 지정합니다.
6. 커밋 메시지를 적고 저장합니다.

버전에 따라 메뉴명이 조금 다를 수 있습니다. 메뉴가 없다면 `파일 → 다운로드 → .ipynb 다운로드`로 저장한 후 GitHub 웹에서 업로드하면 됩니다.

**주의:** Colab에서 직접 저장하면 출력 로그, 이미지, 사용자 디렉터리 등이 노트북에 포함될 수 있습니다. 공개 전에 실행 출력(`런타임 → 모든 출력 삭제` 등)과 경로/비밀키 노출 여부를 확인하세요. 이 패키지의 노트북은 실행 출력이 제거되어 있습니다.

## 큰 데이터 파일은 어떻게 관리하나요?

- AI-Hub 원본·변환 이미지/라벨: **공개 GitHub 업로드 금지**, 라이선스·공유 권한에 맞는 별도 저장소 보관
- B 데이터셋 ZIP: 예시 `MyDrive/Team_Dataset/Dataset/YOLO_dataset_6class.zip` (접근 권한 관리)
- 가중치 `.pt`, `.pth`, `checkpoint_last.pth`: 별도 Drive에 저장, GitHub에는 해당 파일의 저장 구조 및 생성 코드만 기록
- 실험 CSV / 보고서 텍스트: GitHub `results/`, `docs/`에 저장

## 이후 연구 내용 업데이트

- 코드가 바뀌면 해당 `.ipynb`만 다시 GitHub 저장하거나 수정 파일을 업로드해 커밋합니다.
- 새로운 결과 CSV는 `results/`에 추가합니다.
- `README.md`의 주요 성능표와 실험 진행 여부를 갱신합니다.
- 모델별 기록은 `docs/EXPERIMENTS.md`에 세부 설정·검증 결과·실험 날짜를 추가합니다.
- 반드시 같은 Validation과 동일 평가 기준에서 비교하고, 최종 Test는 모델 확정 후 평가합니다.
