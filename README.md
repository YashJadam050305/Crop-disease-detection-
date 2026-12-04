# Automated Crop Disease Detection (Leaf Image Analysis)
MobileNetV2 transfer learning on a 5-class PlantVillage subset (Potato/Tomato), Streamlit app.

Files: app.py (web app), train.py (Colab training), class_names.json, requirements.txt.
IMPORTANT: put `plant_disease_model.keras` (downloaded from Colab) in this folder.

Run: `python -m pip install -r requirements.txt` then `python -m streamlit run app.py`
(or deploy free on Streamlit Community Cloud, Python 3.11).
Limitation: trained on clean-background images; real field photos may be less accurate.
