"""YOLO dataset builder: reuse C: source images via NTFS hard links.

Prerequisites: pandas, prior C:/YOLO_preprocessed outputs and C:/YOLO_dataset/split_index.csv.
This script does NOT train a model or modify original images/labels.
"""
from pathlib import Path
from collections import Counter
import os
import shutil
import pandas as pd

BASE = Path(r"C:\YOLO_preprocessed")
OLD = Path(r"C:\YOLO_dataset")
OUT = Path(r"C:\YOLO_dataset_linked")
SEED = 42
TRAIN_TARGET = 10_000

SPLIT_GROUPS = {
    "train": ["0617", "0619", "0620", "0621", "0624", "0626", "0701", "0702"],
    "val": ["0625", "0704"],
    "test": ["0627", "0628"],
}
EXPECTED_COUNTS = {"train": 10_000, "val": 1_792, "test": 3_906}


def main():
    for file_path in [BASE / "image_index.csv", BASE / "classes.txt", OLD / "split_index.csv"]:
        if not file_path.is_file():
            raise FileNotFoundError(f"필수 파일을 찾을 수 없습니다: {file_path}")
    if OUT.exists():
        raise FileExistsError(
            f"{OUT} 가 이미 존재합니다. 기존 폴더를 자동 삭제하거나 덮어쓰지 않습니다. "
            "이전 실행의 미완성 결과라면 내용을 확인하고 수동 정리한 후 다시 실행하세요."
        )

    classes = [x.strip() for x in (BASE / "classes.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    df = pd.read_csv(BASE / "image_index.csv", dtype={"group_key": str})
    old = pd.read_csv(OLD / "split_index.csv", dtype={"group_key": str})
    required = {"image_name", "image_path", "group_key"}
    if not required.issubset(df.columns) or not {"image_name", "group_key", "split"}.issubset(old.columns):
        raise ValueError("image_index.csv 또는 split_index.csv 필수 열이 없습니다.")
    df["group_key"] = df["group_key"].astype(str).str.zfill(4)
    old["group_key"] = old["group_key"].astype(str).str.zfill(4)
    if df["image_name"].duplicated().any():
        raise ValueError("원본 인덱스에 중복 이미지 이름이 있습니다.")
    if df["image_name"].map(lambda s: Path(s).stem).duplicated().any():
        raise ValueError("서로 다른 이미지의 파일명 stem이 같아 YOLO 라벨이 충돌합니다.")

    all_groups = [g for gs in SPLIT_GROUPS.values() for g in gs]
    if len(all_groups) != len(set(all_groups)) or set(all_groups) != set(df["group_key"]):
        raise ValueError("그룹 배정에 중복 또는 누락이 있습니다.")
    old_train = old[old["split"] == "train"].copy()
    old_train_names = set(old_train["image_name"])
    if len(old_train) != 2800 or len(old_train_names) != 2800:
        raise ValueError("기존 2,800장 Train 인덱스를 확인해 주세요.")
    if not set(old_train["group_key"]).issubset(set(SPLIT_GROUPS["train"])):
        raise ValueError("기존 Train 데이터가 지정된 Train 그룹 이외에 포함됩니다.")

    train_pool = df[df["group_key"].isin(SPLIT_GROUPS["train"])].copy()
    current_train = train_pool[train_pool["image_name"].isin(old_train_names)].copy()
    if len(current_train) != 2800:
        raise ValueError("기존 Train 2,800장을 원본 인덱스에서 모두 찾지 못했습니다.")
    remaining = train_pool[~train_pool["image_name"].isin(old_train_names)]
    extra_n = TRAIN_TARGET - len(current_train)
    if extra_n < 0 or extra_n > len(remaining):
        raise ValueError("Train 추가 표본 수가 유효하지 않습니다.")
    added = remaining.sample(n=extra_n, random_state=SEED)
    splits = {
        "train": pd.concat([current_train, added], ignore_index=True),
        "val": df[df["group_key"].isin(SPLIT_GROUPS["val"])].copy(),
        "test": df[df["group_key"].isin(SPLIT_GROUPS["test"])].copy(),
    }
    for split, part in splits.items():
        if len(part) != EXPECTED_COUNTS[split]:
            raise ValueError(f"{split} 예상 {EXPECTED_COUNTS[split]:,}장, 실제 {len(part):,}장")

    selected = pd.concat([part.assign(split=split) for split, part in splits.items()], ignore_index=True)
    if not selected["image_name"].is_unique:
        raise ValueError("Train/Val/Test에 이미지가 중복되었습니다.")
    if set(splits["train"]["image_name"]) & set(splits["val"]["image_name"]):
        raise ValueError("Train/Val 중복")
    if set(splits["train"]["image_name"]) & set(splits["test"]["image_name"]):
        raise ValueError("Train/Test 중복")

    # Preflight: verify all files and same Windows drive BEFORE creating anything.
    print("원본 이미지/라벨 파일 검증 중...")
    for row in selected.itertuples(index=False):
        img = Path(row.image_path)
        lbl = BASE / "labels" / (Path(row.image_name).stem + ".txt")
        if not img.is_file():
            raise FileNotFoundError(f"원본 이미지 없음: {img}")
        if not lbl.is_file():
            raise FileNotFoundError(f"변환 라벨 없음: {lbl}")
        if img.drive.lower() != OUT.drive.lower():
            raise ValueError(f"하드 링크는 같은 드라이브에서만 가능합니다: {img}")
    if os.stat(Path(OUT.anchor)).st_dev != os.stat(Path(selected.iloc[0]["image_path"])).st_dev:
        raise ValueError("서로 다른 파일 시스템입니다. 하드 링크를 생성할 수 없습니다.")

    print("하드 링크 데이터셋 생성 중 (이미지 바이트는 복사하지 않음)...")
    for split, part in splits.items():
        img_dir = OUT / "images" / split
        lbl_dir = OUT / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=False)
        lbl_dir.mkdir(parents=True, exist_ok=False)
        for row in part.itertuples(index=False):
            src_img = Path(row.image_path)
            target_img = img_dir / src_img.name
            src_lbl = BASE / "labels" / (src_img.stem + ".txt")
            target_lbl = lbl_dir / (src_img.stem + ".txt")
            try:
                os.link(src_img, target_img)  # no actual JPG data copy
            except OSError as e:
                raise OSError(
                    f"하드 링크 생성 실패: {src_img}\n"
                    "원본과 출력 폴더가 모두 동일한 NTFS 볼륨인지 확인하세요. "
                    "자동으로 전체 이미지 복사 방식으로 전환하지 않습니다."
                ) from e
            shutil.copy2(src_lbl, target_lbl)  # small label file; independent copy
        print(f"  {split}: {len(part):,}개 이미지 하드 링크 / 라벨 복사 완료")

    yaml_lines = [
        f'path: "{OUT.resolve().as_posix()}"',
        "train: images/train", "val: images/val", "test: images/test", "names:",
    ]
    yaml_lines += [f"  {i}: {name}" for i, name in enumerate(classes)]
    (OUT / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    selected.to_csv(OUT / "split_index.csv", index=False, encoding="utf-8-sig")

    report = []
    for split, part in splits.items():
        img_dir, lbl_dir = OUT / "images" / split, OUT / "labels" / split
        image_files = list(img_dir.iterdir())
        label_files = list(lbl_dir.glob("*.txt"))
        assert len(image_files) == len(label_files) == EXPECTED_COUNTS[split]
        object_counts, image_counts = Counter(), Counter()
        for lbl in label_files:
            seen = set()
            for line in lbl.read_text(encoding="utf-8").splitlines():
                tokens = line.split()
                if len(tokens) != 5:
                    raise ValueError(f"잘못된 YOLO 라벨: {lbl}")
                cid = int(tokens[0])
                if not (0 <= cid < len(classes)):
                    raise ValueError(f"클래스 ID 오류: {lbl}")
                object_counts[cid] += 1
                seen.add(cid)
            for cid in seen:
                image_counts[cid] += 1
        for cid, name in enumerate(classes):
            report.append({"split": split, "class": name,
                           "object_count": object_counts[cid],
                           "image_count": image_counts[cid]})

    summary = pd.DataFrame(report)
    summary.to_csv(OUT / "split_class_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== 최종 클래스별 이미지 수 ===")
    print(summary.pivot(index="class", columns="split", values="image_count").to_string())
    print("\n=== 그룹별 이미지 수 ===")
    print(pd.crosstab(selected["group_key"], selected["split"]).to_string())
    for split, part in splits.items():
        example = part.iloc[0]
        src_img = Path(example["image_path"])
        dst_img = OUT / "images" / split / src_img.name
        if not os.path.samefile(src_img, dst_img):
            raise RuntimeError(f"하드 링크 동일성 확인 실패: {dst_img}")
    print("\n하드 링크 검증 완료: 각 세트의 표본이 원본 이미지와 동일한 파일입니다.")
    print("완료:", OUT)
    print("※ 원본과 하드 링크 이미지는 동일 파일이므로 어느 쪽에서도 이미지 자체를 덮어쓰지 마세요.")


if __name__ == "__main__":
    main()
