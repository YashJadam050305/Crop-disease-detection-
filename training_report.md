# Training Report — Crop Disease Detection

Model: MobileNetV2 (ImageNet weights), input 224×224, 5 classes.
Run: 2026-12-05, local CPU (4 cores), `python train.py --epochs 3
--fine-tune-epochs 2 --batch 16 --per-class 200`.

## Data

PlantVillage colour images (5 classes, max 200/class, 80/20 train/val
split, seed 42). Potato___healthy has only 152 images in PlantVillage,
so all 152 were used. 20 images (4/class) were held out as `samples/`.

| Class | Train | Val | Samples | Total used |
|---|---:|---:|---:|---:|
| Potato___Early_blight | 157 | 39 | 4 | 200 |
| Potato___healthy | 118 | 30 | 4 | 152 |
| Tomato___Early_blight | 157 | 39 | 4 | 200 |
| Tomato___Late_blight | 157 | 39 | 4 | 200 |
| Tomato___healthy | 157 | 39 | 4 | 200 |
| **Total** | **746** | **186** | **20** | **952** |

## Training

- Stage 1: frozen base, train head only, Adam, 3 epochs.
- Stage 2: unfreeze last 30 layers, fine-tune at lr 1e-5, 2 epochs.
- Augmentation: flip, rotation, zoom, translation, brightness, contrast.
- Early stopping on val_accuracy (patience 3, restore best weights).

| Epoch | Train acc | Val acc |
|---:|---:|---:|
| 1 (head) | 0.610 | 0.860 |
| 2 (head) | 0.843 | 0.919 |
| 3 (head) | 0.866 | 0.919 |
| 4 (fine-tune) | 0.881 | 0.925 |
| 5 (fine-tune) | 0.902 | 0.903 |

## Results (validation set, n=186, best weights)

- **Validation accuracy: 0.9247 (92.5%)**
- Final-epoch train accuracy: 0.9021

Per-class accuracy:

| Class | Accuracy |
|---|---:|
| Potato___Early_blight | 0.974 |
| Potato___healthy | 1.000 |
| Tomato___Early_blight | 0.846 |
| Tomato___Late_blight | 0.846 |
| Tomato___healthy | 0.974 |

Confusion matrix (rows = true, cols = predicted; order:
Potato___Early_blight, Potato___healthy, Tomato___Early_blight,
Tomato___Late_blight, Tomato___healthy):

```
38  0  1  0  0
 0 30  0  0  0
 0  0 33  5  1
 0  0  3 33  3
 0  0  0  1 38
```

Main confusion is Tomato Early blight vs Late blight (5 + 3 mix-ups) —
the two diseases look similar. Smoke test (`test_predict.py`):
5/5 sample images classified correctly.

## Artefact

- `plant_disease_model.keras` — 21 MB (includes optimizer state).
- Full history/metrics: `training_report.json`.
