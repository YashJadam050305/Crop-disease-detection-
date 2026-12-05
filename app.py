"""Crop Disease Detection -- Streamlit app.

Upload (or photograph) a potato or tomato leaf and the MobileNetV2
model classifies it into one of 5 PlantVillage classes, with treatment
advice for each outcome.

Preprocessing must match training exactly: the model itself contains
the Rescaling(1/127.5, offset=-1) layer, so the app feeds raw 0-255
float32 pixels (resized to 224x224) and must NOT rescale again.
"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "plant_disease_model.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"
SAMPLES_DIR = BASE_DIR / "samples"
IMG_SIZE = 224
THRESHOLD = 0.75

# Treatment / care advice, keyed by the full class name.
ADVICE = {
    "Potato___Early_blight": (
        "Early blight (Alternaria solani) -- brown spots with concentric rings "
        "on older leaves. Remove and destroy infected leaves (do not compost "
        "them). Apply a fungicide such as mancozeb or chlorothalonil, following "
        "the label dose and safety waiting period. Water at the base of the "
        "plant, avoid wetting the leaves, improve airflow by spacing plants, "
        "and mulch to stop soil splashing onto leaves. Rotate crops -- do not "
        "plant potato or tomato in the same bed next season."
    ),
    "Potato___healthy": (
        "The leaf looks healthy. Keep watering at the base, give the plant "
        "sunlight and airflow, remove weeds, and check the leaves weekly for "
        "dark spots or yellowing so any disease is caught early. Avoid "
        "overhead watering, which spreads fungal spores."
    ),
    "Tomato___Early_blight": (
        "Early blight (Alternaria solani) -- brown spots with concentric rings, "
        "usually starting on lower, older leaves. Remove affected leaves at "
        "once and destroy them (do not compost). Spray a fungicide such as "
        "mancozeb or chlorothalonil as per the label. Water at soil level, "
        "avoid wetting foliage, stake plants for airflow, mulch the soil, and "
        "rotate crops away from tomato/potato next season."
    ),
    "Tomato___Late_blight": (
        "Late blight (Phytophthora infestans) -- fast-spreading and serious. "
        "Remove and destroy infected plants/leaves immediately (bag them, do "
        "not compost) to protect neighbouring plants. Apply a copper-based "
        "fungicide or chlorothalonil as per the label, keep leaves dry, avoid "
        "overhead watering, improve drainage and airflow, and do not plant "
        "tomato or potato in the same soil next season. Act quickly -- late "
        "blight can destroy a crop in days in wet weather."
    ),
    "Tomato___healthy": (
        "The leaf looks healthy. Keep watering at the base, stake the plant "
        "for airflow, mulch to keep soil off the leaves, and inspect weekly "
        "for spots or mould. Remove lower leaves that touch the soil."
    ),
}

DISPLAY_NAMES = {
    "Potato___Early_blight": "Potato - Early blight",
    "Potato___healthy": "Potato - Healthy",
    "Tomato___Early_blight": "Tomato - Early blight",
    "Tomato___Late_blight": "Tomato - Late blight",
    "Tomato___healthy": "Tomato - Healthy",
}


@st.cache_resource
def load_model_and_classes():
    """Load the model + class names, or return (None, None) with a reason."""
    import tensorflow as tf

    if not MODEL_PATH.exists():
        return None, None, (
            f"Model file not found: `{MODEL_PATH.name}`. "
            "Train it first with `python train.py` (see README), or make sure "
            "the model file is present next to app.py."
        )
    if not CLASSES_PATH.exists():
        return None, None, "Class names file `class_names.json` is missing."
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        class_names = json.loads(CLASSES_PATH.read_text())
    except Exception as exc:  # corrupt / incompatible model file
        return None, None, f"Could not load the model: {exc}"
    return model, class_names, None


def predict(model, class_names, image: Image.Image):
    """Return (top-3 [(name, prob)], best_name, best_prob)."""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    # Raw 0-255 float32: the model's own Rescaling layer maps to [-1, 1].
    x = np.array(img, dtype="float32")[None, ...]
    probs = model.predict(x, verbose=0)[0]
    order = np.argsort(probs)[::-1][:3]
    top3 = [(class_names[i], float(probs[i])) for i in order]
    return top3, top3[0][0], top3[0][1]


def show_result(best, conf, top3):
    if conf < THRESHOLD:
        st.warning(
            f"Low confidence ({conf:.1%}) -- the model is not sure. "
            "Try a clearer, well-lit photo of a single leaf filling the frame."
        )
    else:
        st.success(f"**{DISPLAY_NAMES.get(best, best)}**  ({conf:.1%})")
    if best in ADVICE:
        st.info(ADVICE[best])
    st.subheader("Top 3 predictions")
    for name, prob in top3:
        st.write(f"{DISPLAY_NAMES.get(name, name)}")
        st.progress(prob, text=f"{prob:.1%}")


st.set_page_config(page_title="Crop Disease Detection", page_icon="🌿")
st.title("🌿 Crop Disease Detection")
st.write(
    "Upload a photo of a **potato or tomato leaf** and the model will "
    "detect Early blight, Late blight, or a healthy leaf -- with treatment "
    "advice. Trained on PlantVillage leaf images (MobileNetV2)."
)

model, class_names, load_error = load_model_and_classes()
if load_error:
    st.error(load_error)
    st.stop()

tab_upload, tab_camera, tab_samples = st.tabs(
    ["📁 Upload photo", "📷 Take a photo", "🌱 Try a sample"])

with tab_upload:
    uploaded = st.file_uploader(
        "Leaf image", type=["jpg", "jpeg", "png"],
        help="A clear photo of one leaf, well lit, filling the frame.")
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded leaf", use_container_width=True)
        with st.spinner("Analysing leaf..."):
            top3, best, conf = predict(model, class_names, image)
        show_result(best, conf, top3)

with tab_camera:
    photo = st.camera_input("Take a photo of the leaf")
    if photo is not None:
        image = Image.open(photo).convert("RGB")
        with st.spinner("Analysing leaf..."):
            top3, best, conf = predict(model, class_names, image)
        show_result(best, conf, top3)

with tab_samples:
    st.write("No photo handy? Try one of the sample leaves:")
    if SAMPLES_DIR.exists():
        # One sample image per class (first file in each class folder).
        sample_files = []
        for class_dir in sorted(SAMPLES_DIR.iterdir()):
            if class_dir.is_dir():
                first = sorted(class_dir.glob("*.jpg"))
                if first:
                    sample_files.append(first[0])
        if not sample_files:
            st.write("No sample images found in `samples/`.")
        cols = st.columns(min(5, len(sample_files)) or 1)
        for col, path in zip(cols, sample_files):
            with col:
                st.image(str(path), caption=DISPLAY_NAMES.get(
                    path.parent.name, path.parent.name),
                    use_container_width=True)
                if st.button("Analyse", key=f"sample-{path.parent.name}"):
                    image = Image.open(path).convert("RGB")
                    with st.spinner("Analysing leaf..."):
                        top3, best, conf = predict(model, class_names, image)
                    show_result(best, conf, top3)
    else:
        st.write("No sample images found in `samples/`.")

st.caption(
    "⚠️ This tool gives a preliminary indication only and is not a "
    "substitute for expert advice. Confirm serious cases (especially "
    "late blight) with a local agricultural expert or extension service "
    "before spraying or removing crops."
)
