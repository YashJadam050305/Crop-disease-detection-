import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Crop Disease Detection", page_icon="🌿")

@st.cache_resource
def load():
    m = tf.keras.models.load_model("plant_disease_model.keras")
    names = json.load(open("class_names.json"))
    return m, names

model, class_names = load()
THRESHOLD = 0.75

tips = {
    "healthy": "Plant healthy lag raha hai. Regular watering aur dekhbhal jaari rakho.",
    "Early_blight": "Early blight: infected patte hatao, fungicide (mancozeb/chlorothalonil) use karo, patton par pani na daalo.",
    "Late_blight": "Late blight: turant infected paudhe hatao, copper-based fungicide lagao, nami kam rakho.",
}

st.title("🌿 Crop Disease Detection")
st.write("Potato / Tomato ke patte ki photo upload karo.")

file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)
    x = np.array(img.resize((224, 224)), dtype="float32")[None]
    probs = model.predict(x)[0]
    top = np.argsort(probs)[::-1][:3]
    best = class_names[top[0]]
    conf = float(probs[top[0]])
    if conf < THRESHOLD:
        st.warning(f"Not sure ({conf:.1%}). Clear leaf photo try karo.")
    else:
        st.success(f"{best.replace('___', ' - ')}  ({conf:.1%})")
        for k, v in tips.items():
            if best.endswith(k):
                st.info(v)
    st.subheader("Top 3")
    for i in top:
        st.write(f"{class_names[i]}: {probs[i]:.1%}")
