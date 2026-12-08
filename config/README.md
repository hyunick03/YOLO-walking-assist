# 데이터셋 설정 파일 안내 (`config/`)

이 폴더는 **학습 데이터 자체가 아니라**, YOLO 모델이 읽는 데이터셋의 위치와 클래스 ID를 정의합니다. 원본 이미지·라벨·ZIP·학습 가중치는 이 GitHub 저장소에 포함하지 않습니다.

## 어떤 YAML을 사용하나요?

| 실험 | 모델·목적 | 설정 파일 | 데이터셋 |
| --- | --- | --- | --- |
| A | YOLO11n으로 초기 10클래스 실험 | `data_10.yaml` | `YOLO_dataset_linked` (10클래스) |
| B | YOLO11n·11s·11m 등 최종 모델 비교 | `data_6.yaml` | `YOLO_dataset_6class` (6클래스) |
| C | YOLO11n, B 학습셋에 추가 데이터를 반영한 선정 실험 | 별도 실행 시 해당 데이터 루트로 조정 | 6클래스, Train 10,500장 |
| D | YOLO11n, C에 추가 증강을 반영한 선정 실험 | 별도 실행 시 해당 데이터 루트로 조정 | 6클래스, Train 11,500장 |

C·D의 **실제 압축 해제 폴더명과 학습 당시 사용한 YAML 경로가 이 저장소 자료만으로는 확정되지 않기 때문에**, 아직 C·D용 실행 YAML을 만들어 단정하지 않았습니다. C·D 설정은 해당 원본 노트북의 데이터 경로를 확인한 후 추가하세요.

## 클래스 ID — 절대 섞지 마세요

**A: 10개 클래스 (YOLO 라벨 0~9)**

`person`, `car`, `bicycle`, `motorcycle`, `truck`, `pole`, `tree_trunk`, `bollard`, `movable_signage`, `barricade`

**B·C·D: 6개 클래스 (YOLO 라벨 0~5)**

`person`, `vehicle`, `two_wheeler`, `vertical_obstacle`, `bollard`, `movable_signage`

Faster R-CNN에서는 배경(background)이 클래스 0이므로, 이 6클래스 라벨이 모델 내부에서 **1~6으로 변환**되며 분류기의 `num_classes=7`입니다. YOLO YAML의 ID 0~5를 직접 변경하지 마세요.

A와 B는 **클래스 정의 자체가 다르므로** 전체 mAP 수치만으로 실험 우열을 직접 판단하면 안 됩니다.

## 경로 사용법

두 YAML의 `path:`에는 **Colab에서 압축을 풀었다고 가정한 예시 절대 경로**가 들어 있습니다.

```text
/content/YOLO_dataset_linked/         # A용 예시
/content/YOLO_dataset_6class/         # B용 예시
```

실제로 이 경로가 존재한다고 보장하는 것은 아닙니다. ZIP 파일 경로(`.../YOLO_dataset_6class.zip`)를 `path`에 넣으면 안 됩니다. 압축을 푼 후 `images/train`, `images/val`, `images/test` 및 대응하는 `labels/` 폴더가 있는 **데이터셋 루트**를 입력하세요. Windows에서 작업하면 기존 로컬 디렉터리(`C:/YOLO_dataset_linked`, `C:/YOLO_dataset_6class`)에 맞게 `path`만 바꿀 수 있습니다.

권장 데이터 폴더 구조:

```text
YOLO_dataset_6class/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

다음 Colab 코드는 **학습 없이** 현재 데이터셋을 검사하고 런타임용 YAML만 따로 저장합니다. GitHub 원본 YAML을 덮어쓰지 않습니다.

```python
from pathlib import Path
import yaml

# 저장소를 /content/YOLO-walking-assist 에 clone했다는 예시
repo_yaml = Path('/content/YOLO-walking-assist/config/data_6.yaml')
dataset_root = Path('/content/YOLO_dataset_6class')  # 실제 압축 해제 경로로 수정

cfg = yaml.safe_load(repo_yaml.read_text(encoding='utf-8'))
required = ('train', 'val', 'test')
for split in required:
    images_dir = dataset_root / cfg[split]
    labels_dir = dataset_root / 'labels' / split
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f'{split}: images={images_dir}, labels={labels_dir}')
    count = sum(p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
                for p in images_dir.iterdir())
    print(f'{split}: {count:,} images')

cfg['path'] = str(dataset_root.resolve())
runtime_yaml = Path('/content/data_6_runtime.yaml')
runtime_yaml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
print('평가/학습에 사용할 YAML:', runtime_yaml)
```

B 데이터셋의 기존 기록상 이미지 수는 Train **10,000**, Validation **1,792**, Test **3,906**입니다. **특히 B의 일부 압축 파일은 Test 일부만 포함됐던 이력이 있으므로, Test 3,906장인지 꼭 확인**하세요. 경로가 존재하고 클래스 수가 맞아도 이미지 구성이 다르면 같은 평가가 아닙니다. 이미지를 평가에 활용할 때는 파일명/해시 등으로 분할 일치 여부를 확인하는 것이 좋습니다.

## 예시 실행

```python
from ultralytics import YOLO
model = YOLO('yolo11s.pt')
# 경로 검사 후 만든 런타임용 설정 사용
model.val(data='/content/data_6_runtime.yaml', split='test', imgsz=640)
```

실제 실험 결과 재현 시에는 해당 실험의 `best.pt` 가중치, 라이브러리 버전 및 평가 설정을 사용해야 합니다. `yolo11s.pt`는 예제의 초기 사전학습 가중치일 뿐, 팀의 최종 학습 모델이 아닙니다.

## 데이터 공유

AI-Hub 원본·가공 데이터 및 라벨을 공개 GitHub에 업로드하지 않습니다. 교수님과 Google Drive로 자료를 공유할 때도 **데이터 이용 약관상 허용 범위**를 확인하고, 필요한 자료에만 제한적으로 접근 권한을 부여합니다. 공개 README에는 개인 Drive 경로나 비공개 공유 URL을 임의로 넣지 마세요.

데이터셋 구성 차이와 분할 설명은 `docs/DATASET.md`를 참고하세요.
