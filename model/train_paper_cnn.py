import keras as k
import argparse
import math

from model.paper_cnn import build_paper_cnn
from role1_deliverables.data.preprocessing import get_dataset_dir, get_tf_datasets, BATCH_SIZE, DEFAULT_INVERT


DATASET_DIR = get_dataset_dir(local_dir="role1_deliverables/data/HMBD-v1")
ADAM_OPTIMIZER = k.optimizers.Adam(learning_rate=0.001)
SPARSE_CATEGORICAL_CE_LOSS = k.losses.SparseCategoricalCrossentropy()



argument_parser = argparse.ArgumentParser()
argument_parser.add_argument("--seed", type=int, default=42)
args = argument_parser.parse_args()
k.utils.set_random_seed(seed=args.seed)

train_ds, val_ds, _ = get_tf_datasets(
                        splits_csv="role1_deliverables/data/splits/splits.csv",
                        dataset_dir=DATASET_DIR,
                        img_size=(32, 32),
                        batch_size=BATCH_SIZE,
                        invert_colors=DEFAULT_INVERT,
                        seed=args.seed
                    )

model = build_paper_cnn(
            input_shape=(32,32,1),
            num_classes=115
        )

model.compile(
    optimizer=ADAM_OPTIMIZER,
    loss=SPARSE_CATEGORICAL_CE_LOSS,
    metrics=["accuracy"]
)

def learning_rate_scheduler(epoch, learning_rate):
    new_learning_rate = learning_rate * math.exp(-0.01)
    return new_learning_rate




lr_scheduler = k.callbacks.LearningRateScheduler(learning_rate_scheduler)
model_checkpoint = k.callbacks.ModelCheckpoint(
                        filepath=f"model/checkpoints/best_model_seed_{args.seed}.keras",
                        monitor="val_accuracy",
                        save_best_only=True
                    )
csv_logger = k.callbacks.CSVLogger(
                filename=f"model/logs/training_log_seed_{args.seed}.csv"
            )

model.fit(
    x=train_ds,
    epochs=30,
    validation_data=val_ds,
    callbacks=[lr_scheduler ,model_checkpoint, csv_logger]
)