import os
import subprocess
import numpy as np
import pandas as pd
import tensorflow as tf

SEED = 42
IMG_SIZE = (64, 64)
BATCH_SIZE = 128
DEFAULT_INVERT = True


def get_dataset_dir(local_dir="HMBD-v1"):
    """
    Returns the clean official GitHub HMBD-v1 directory, cloning it if missing.
    (Avoids the Kaggle mirror which contains 17,382 corrupted 429 files.)
    """
    for candidate in [local_dir, "/content/HMBD-v1", "/kaggle/working/HMBD-v1"]:
        if os.path.exists(os.path.join(candidate, "Dataset")):
            return candidate

    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/HossamBalaha/HMBD-v1.git",
            local_dir,
        ],
        check=True,
    )
    return local_dir


def preprocess_image(file_path, img_size=IMG_SIZE, invert_colors=DEFAULT_INVERT):
    img_bytes = tf.io.read_file(file_path)
    img = tf.image.decode_image(img_bytes, channels=1, expand_animations=False)
    img.set_shape([None, None, 1])
    img = tf.cast(img, tf.float32)
    if invert_colors:
        img = 255.0 - img
    img = tf.image.resize(img, img_size, method=tf.image.ResizeMethod.AREA)
    img = img / 255.0
    return tf.clip_by_value(img, 0.0, 1.0)


def get_tf_datasets(
    splits_csv="splits/splits.csv",
    dataset_dir=None,
    img_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    invert_colors=DEFAULT_INVERT,
    seed=SEED,
):
    if dataset_dir is None:
        dataset_dir = get_dataset_dir()

    df = pd.read_csv(splits_csv)

    def make_ds(split_name, shuffle=False):
        sub = df[df["split"] == split_name]
        paths = [os.path.join(dataset_dir, p) for p in sub["rel_path"].values]
        labels = sub["label"].values.astype(np.int32)
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(sub), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(
            lambda p, y: (preprocess_image(p, img_size, invert_colors), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return make_ds("train", True), make_ds("val", False), make_ds("test", False)
