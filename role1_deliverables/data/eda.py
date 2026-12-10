import os
import random
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Headless backend for running via terminal/servers
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
import tensorflow as tf

from preprocessing import SEED, IMG_SIZE, get_dataset_dir, preprocess_image

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def collect_dataset_metadata(dataset_dir):
    """Walks dataset_dir, checks image integrity, and builds a clean metadata DataFrame."""
    all_files = []
    for root, _, files in os.walk(dataset_dir):
        for fname in files:
            if os.path.splitext(fname)[1].lower() in VALID_EXTENSIONS:
                all_files.append((root, fname))

    print(f"Found {len(all_files)} image files. Checking integrity...")

    records = []
    corrupted_count = 0
    sample_shapes = []

    for root, fname in tqdm(all_files, desc="Validating images"):
        full_path = os.path.join(root, fname)
        rel_path = os.path.relpath(full_path, dataset_dir)
        class_name = os.path.basename(root)
        try:
            if os.path.getsize(full_path) == 0:
                corrupted_count += 1
                continue
            with Image.open(full_path) as img:
                if len(sample_shapes) < 10:
                    sample_shapes.append((img.size, img.mode))
            records.append({"rel_path": rel_path, "class_name": class_name})
        except Exception:
            corrupted_count += 1

    df = pd.DataFrame(records)
    classes = sorted(df["class_name"].unique())
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    df["label"] = df["class_name"].map(class_to_idx)

    return df, corrupted_count, sample_shapes


def run_eda(dataset_dir=None, output_dir="results", seed=SEED):
    set_seed(seed)
    if dataset_dir is None:
        dataset_dir = get_dataset_dir()

    os.makedirs(output_dir, exist_ok=True)
    df, corrupted_count, sample_shapes = collect_dataset_metadata(dataset_dir)

    # 1. Print EDA Summary
    class_counts = df["class_name"].value_counts()
    print("\n================ EDA SUMMARY ================")
    print(f"Total valid images    : {len(df)}")
    print(f"Corrupted / skipped   : {corrupted_count}")
    print(f"Total classes         : {len(class_counts)}")
    print(f"Sample orig (W,H,mode): {sample_shapes[0]}")
    print(f"Min images per class  : {class_counts.min()} ({class_counts.idxmin()})")
    print(f"Max images per class  : {class_counts.max()} ({class_counts.idxmax()})")
    print(f"Mean images per class : {class_counts.mean():.1f}")

    # 2. Check background intensity on 20 random images
    sample_means = []
    for rel_p in df["rel_path"].sample(20, random_state=seed):
        with Image.open(os.path.join(dataset_dir, rel_p)) as img:
            arr = np.array(img.convert("L"))
            sample_means.append(arr.mean())

    avg_intensity = float(np.mean(sample_means))
    should_invert = bool(avg_intensity > 127.0)
    print(f"Average pixel intensity: {avg_intensity:.1f} -> Color Inversion needed? {should_invert}")

    # 3. Plot & save class distribution
    counts = class_counts.sort_values(ascending=False)
    plt.figure(figsize=(14, 4))
    plt.bar(range(len(counts)), counts.values, color="#2E6B9E")
    plt.title(f"HMBD-v1 Class Distribution ({len(counts)} Classes, {len(df)} Images)")
    plt.xlabel("Class Index (Sorted by Count)")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    dist_path = os.path.join(output_dir, "class_distribution.png")
    plt.savefig(dist_path, dpi=150)
    plt.close()

    # 4. Plot & save Before vs After Preprocessing grid (8 random samples)
    samples = df.sample(n=8, random_state=seed).reset_index(drop=True)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))

    for i, row in samples.iterrows():
        full_path = os.path.join(dataset_dir, row["rel_path"])
        with Image.open(full_path) as img:
            orig_img = img.convert("L")
        proc_img = preprocess_image(
            full_path, img_size=IMG_SIZE, invert_colors=should_invert
        ).numpy().squeeze()

        axes[0, i].imshow(orig_img, cmap="gray")
        axes[0, i].set_title(f"Orig: {row['class_name']}", fontsize=8)
        axes[0, i].axis("off")

        axes[1, i].imshow(proc_img, cmap="gray")
        axes[1, i].set_title("64x64 Proc", fontsize=8)
        axes[1, i].axis("off")

    plt.suptitle("Before (Top) vs After Preprocessing (Bottom)")
    plt.tight_layout()
    prep_path = os.path.join(output_dir, "preprocessing_check.png")
    plt.savefig(prep_path, dpi=150)
    plt.close()

    print(f"Saved plots -> {dist_path} & {prep_path}")
    return df


if __name__ == "__main__":
    run_eda()