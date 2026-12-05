# Automated Crop Disease Detection (Leaf Image Analysis)

Upload a photo of a **potato or tomato leaf** and the app classifies it
as healthy, Early blight, or Late blight — with treatment advice.
Built with MobileNetV2 transfer learning on a 5-class PlantVillage
subset, served by a Streamlit app.

## Results (this run)

- **Validation accuracy: 92.5%** (186 held-out images; see
  `training_report.md` / `training_report.json`)
- Per-class: Potato Early blight 97%, Potato healthy 100%, Tomato Early
  blight 85%, Tomato Late blight 85%, Tomato healthy 97%
- Smoke test: `python test_predict.py` → 5/5 sample images correct
- Model: `plant_disease_model.keras`, 21 MB

## Files

| File | What it is |
|---|---|
| `app.py` | Streamlit app (upload / camera / sample images) |
| `train.py` | Training script (local + Colab, argparse) |
| `prepare_data.py` | Downloads + prepares the 5-class dataset |
| `test_predict.py` | Smoke test: predicts one sample per class |
| `plant_disease_model.keras` | Trained model (21 MB) |
| `class_names.json` | The 5 class names |
| `training_report.json` / `.md` | Metrics from the training run |
| `data/` | Training/validation images (gitignored, 952 images) |
| `samples/` | 20 demo images, 4 per class |
| `requirements.txt` | Pinned dependencies |
| `.streamlit/config.toml` | Streamlit server config |

## Run locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

## Retrain

```bash
python train.py --epochs 3 --fine-tune-epochs 2 --batch 16 --per-class 200
```

If `data/` is missing, `train.py` downloads the dataset automatically
via `prepare_data.py`. Options: `--data`, `--epochs`,
`--fine-tune-epochs`, `--per-class`, `--batch`, `--img-size`, `--output`.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (including `plant_disease_model.keras`,
   `samples/`, and `class_names.json`).
2. At [share.streamlit.io](https://share.streamlit.io): New app →
   pick the repo, branch `main`, main file `app.py`, Python **3.11**.
3. Deploy. `requirements.txt` is pinned and Python 3.11-compatible
   (tensorflow-cpu 2.22.0 publishes a cp311 wheel).

Note: the 21 MB model file is committed to the repo (GitHub's 100 MB
file limit is not an issue). `data/` is gitignored and is not needed
for deployment.

## Dataset

PlantVillage (Mohanty et al., 2016): *Using Deep Learning for Image-Based
Plant Disease Detection*, Frontiers in Plant Science 7:1419.
DOI: 10.3389/fpls.2016.01419. Colour images, 5 classes used here
(Potato Early blight / healthy; Tomato Early blight / Late blight /
healthy). Images were fetched from the Hugging Face mirror
`leoho36/plant_village_dataset` (same PlantVillage release; the
`mohanty/PlantVillage` dataset on HF only lists file paths, not image
bytes). Full archive mirror:
https://github.com/spMohanty/PlantVillage-Dataset

## Limitations

- Trained on clean-background PlantVillage photos (single leaf on a
  plain background). Real field photos — cluttered backgrounds, multiple
  leaves, poor light — will be less accurate.
- Only potato and tomato, only Early/Late blight + healthy. Other crops
  or diseases are out of scope and may be misclassified with high
  confidence; the app warns when confidence is below 75%.
- Early vs Late blight on tomato is the main confusion (see report).
- Advice is general guidance, not a substitute for expert advice.
  Confirm serious cases (especially late blight) with a local
  agricultural expert before spraying or removing crops.
