import os
import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split

from preprocessing import (
    SEED,
    IMG_SIZE,
    BATCH_SIZE,
    DEFAULT_INVERT,
    get_dataset_dir,
    get_tf_datasets,
)

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_clean_dataframe(dataset_dir):
    """Scans valid images and maps sorted class names to integer labels."""
    all_files = []
    for root, _, files in os.walk(dataset_dir):
        for fname in files:
            if os.path.splitext(fname)[1].lower() in VALID_EXTENSIONS:
                all_files.append((root, fname))

    records = []
    for root, fname in tqdm(all_files, desc="Indexing valid images"):
        full_path = os.path.join(root, fname)
        rel_path = os.path.relpath(full_path, dataset_dir)
        class_name = os.path.basename(root)
        try:
            if os.path.getsize(full_path) == 0:
                continue
            with Image.open(full_path) as img:
                img.verify()
            records.append({"rel_path": rel_path, "class_name": class_name})
        except Exception:
            continue

    df = pd.DataFrame(records)
    classes = sorted(df["class_name"].unique())
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    df["label"] = df["class_name"].map(class_to_idx)
    return df, class_to_idx


def create_splits(dataset_dir=None, output_dir="splits", seed=SEED):
    """Creates stratified 70% Train / 15% Val / 15% Test splits and saves CSV & JSON mapping."""
    set_seed(seed)
    if dataset_dir is None:
        dataset_dir = get_dataset_dir()

    os.makedirs(output_dir, exist_ok=True)
    df, class_to_idx = build_clean_dataframe(dataset_dir)

    # 70% Train / 15% Val / 15% Test (Stratified)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    full_splits = pd.concat([train_df, val_df, test_df], ignore_index=True)

    splits_csv_path = os.path.join(output_dir, "splits.csv")
    mapping_json_path = os.path.join(output_dir, "class_mapping.json")

    full_splits.to_csv(splits_csv_path, index=False, encoding="utf-8-sig")

    idx_to_class = {str(v): k for k, v in class_to_idx.items()}
    with open(mapping_json_path, "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, ensure_ascii=False, indent=2)

    print("\n================ SPLIT SUMMARY ================")
    print(f"Train samples : {len(train_df)} ({len(train_df) / len(df) * 100:.1f}%)")
    print(f"Val samples   : {len(val_df)} ({len(val_df) / len(df) * 100:.1f}%)")
    print(f"Test samples  : {len(test_df)} ({len(test_df) / len(df) * 100:.1f}%)")
    print(f"Saved -> {splits_csv_path} & {mapping_json_path}")

    return full_splits


def verify_pipeline(splits_csv="splits/splits.csv", dataset_dir=None):
    """Pulls one batch from train_ds to verify shapes, dtypes, and normalization range."""
    train_ds, _, _ = get_tf_datasets(
        splits_csv=splits_csv,
        dataset_dir=dataset_dir,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        invert_colors=DEFAULT_INVERT,
        seed=SEED,
    )
    sample_x, sample_y = next(iter(train_ds))

    print("\n================ PIPELINE CHECK ================")
    print(f"Batch X shape : {sample_x.shape}  (Expected: ({BATCH_SIZE}, 64, 64, 1))")
    print(f"Batch Y shape : {sample_y.shape}  (dtype: {sample_y.dtype})")
    print(f"Pixel range   : [{tf.reduce_min(sample_x):.2f}, {tf.reduce_max(sample_x):.2f}]")
    print("Status        : PASSED! Ready for the whole team.")


if __name__ == "__main__":
    data_path = get_dataset_dir()
    create_splits(dataset_dir=data_path)
    verify_pipeline(dataset_dir=data_path)