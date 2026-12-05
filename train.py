"""Train the crop-disease classifier (MobileNetV2 transfer learning).

Works locally and in Google Colab. If ``--data`` does not exist yet,
the 5-class PlantVillage subset is downloaded first (see
``prepare_data.py`` -- Hugging Face selective download, GitHub archive
as fallback).

Model design (matches the original project):
  * input 224x224, MobileNetV2 (ImageNet weights) as frozen base
  * augmentation: flip / rotation / zoom / translation / brightness /
    contrast; Rescaling(1/127.5, offset=-1) so inputs are in [-1, 1]
    exactly as MobileNetV2 expects -- the saved model therefore takes
    raw 0-255 float32 images, and ``app.py`` must NOT rescale again.
  * stage 1: train the classification head, Adam, ~5 epochs
  * stage 2: unfreeze the last 30 base layers, fine-tune at lr 1e-5

Usage:
    python train.py [--data data] [--epochs 5] [--fine-tune-epochs 4]
                    [--per-class 300] [--output plant_disease_model.keras]
                    [--batch 16] [--img-size 224]

Outputs: the model file, ``class_names.json`` and ``training_report.json``
in the repo root. Prints a classification report + confusion matrix.
"""
import argparse
import json
import os
import sys
from pathlib import Path

# Keep TF thread usage modest so a small CPU box / Colab stays stable.
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

CLASSES = [
    "Potato___Early_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
]


def build_model(img_size: int, n_classes: int):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    aug = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomBrightness(0.3),
        layers.RandomContrast(0.3),
    ])
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3), include_top=False,
        weights="imagenet")
    base.trainable = False
    inp = layers.Input((img_size, img_size, 3))
    x = aug(inp)
    # MobileNetV2 preprocessing: 0-255 -> [-1, 1]. Inside the model, so
    # inference code feeds raw 0-255 float32 pixels.
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out), base


def evaluate(model, val_ds, class_names):
    """Return accuracy, per-class accuracy and confusion matrix."""
    import numpy as np

    y_true, y_pred = [], []
    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1).tolist())
        y_true.extend(labels.numpy().tolist())
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(class_names)
    conf = [[int(((y_true == i) & (y_pred == j)).sum())
             for j in range(n)] for i in range(n)]
    per_class = {}
    for i, name in enumerate(class_names):
        total = int((y_true == i).sum())
        per_class[name] = round(conf[i][i] / total, 4) if total else None
    return {
        "val_accuracy": round(float((y_true == y_pred).mean()), 4),
        "per_class_accuracy": per_class,
        "confusion_matrix": conf,
        "confusion_labels": class_names,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train crop disease classifier")
    ap.add_argument("--data", default="data",
                    help="Folder with train/<class> and val/<class>")
    ap.add_argument("--epochs", type=int, default=5,
                    help="Head-training epochs (frozen base)")
    ap.add_argument("--fine-tune-epochs", type=int, default=4)
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--output", default="plant_disease_model.keras")
    args = ap.parse_args()

    data_dir = (REPO_ROOT / args.data).resolve()
    if not (data_dir / "train").exists():
        print(f"Dataset not found at {data_dir}; downloading it now ...")
        from prepare_data import ensure_dataset
        ensure_dataset(data_dir, REPO_ROOT / "samples", args.per_class)

    import tensorflow as tf
    import numpy as np

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train", image_size=(args.img_size, args.img_size),
        batch_size=args.batch, seed=42)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "val", image_size=(args.img_size, args.img_size),
        batch_size=args.batch, seed=42)
    class_names = train_ds.class_names
    print("Classes:", class_names)
    assert class_names == sorted(CLASSES), \
        f"Unexpected classes on disk: {class_names}"
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)

    model, base = build_model(args.img_size, len(class_names))
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True)

    print(f"=== Stage 1: train head ({args.epochs} epochs, frozen base) ===")
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=args.epochs, callbacks=[early])

    print("=== Stage 2: fine-tune last 30 layers (lr 1e-5) ===")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds,
                   epochs=args.fine_tune_epochs, callbacks=[early])

    history = {k: [round(float(v), 4) for v in h1.history[k] + h2.history[k]]
               for k in h1.history}
    metrics = evaluate(model, val_ds, class_names)
    print("\nValidation accuracy:", metrics["val_accuracy"])
    print("Per-class accuracy:", json.dumps(metrics["per_class_accuracy"], indent=2))
    print("Confusion matrix (rows=true, cols=predicted):")
    print("     " + " ".join(f"{c[:12]:>12}" for c in class_names))
    for name, row in zip(class_names, metrics["confusion_matrix"]):
        print(f"{name[:12]:>12} " + " ".join(f"{v:12d}" for v in row))
    try:
        from sklearn.metrics import classification_report
        y_true, y_pred = [], []
        for images, labels in val_ds:
            y_pred.extend(np.argmax(model.predict(images, verbose=0), axis=1).tolist())
            y_true.extend(labels.numpy().tolist())
        print("\n" + classification_report(y_true, y_pred, target_names=class_names))
    except ImportError:
        print("(sklearn not installed; skipping classification_report)")

    out_path = (REPO_ROOT / args.output).resolve()
    model.save(out_path)
    print(f"Saved model: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    json.dump(class_names, open(REPO_ROOT / "class_names.json", "w"), indent=2)

    report = {
        "img_size": args.img_size, "batch": args.batch,
        "head_epochs": args.epochs,
        "fine_tune_epochs": args.fine_tune_epochs,
        "classes": class_names,
        "train_accuracy": history["accuracy"][-1],
        "history": history,
        **metrics,
    }
    with open(REPO_ROOT / "training_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Saved training_report.json and class_names.json")


if __name__ == "__main__":
    main()
