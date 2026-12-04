# Run in Google Colab. Dataset: PlantVillage (folders per class) at DATA.
import os, random, shutil, json, tensorflow as tf
from tensorflow.keras import layers, models
DATA = "PlantVillage"; SUB = "subset"; IMG = 224; BATCH = 32
CLASSES = ["Potato___Early_blight","Potato___healthy","Tomato___Early_blight","Tomato___Late_blight","Tomato___healthy"]
random.seed(42)
for c in CLASSES:
    files = os.listdir(f"{DATA}/{c}"); random.shuffle(files)
    os.makedirs(f"{SUB}/{c}", exist_ok=True)
    for f in files[:min(300, len(files))]:
        shutil.copy(f"{DATA}/{c}/{f}", f"{SUB}/{c}/{f}")
kw = dict(validation_split=0.2, seed=42, image_size=(IMG, IMG), batch_size=BATCH)
train = tf.keras.utils.image_dataset_from_directory(SUB, subset="training", **kw)
val = tf.keras.utils.image_dataset_from_directory(SUB, subset="validation", **kw)
names = train.class_names
aug = tf.keras.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.2),
    layers.RandomZoom(0.2), layers.RandomTranslation(0.1, 0.1), layers.RandomBrightness(0.3), layers.RandomContrast(0.3)])
base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
base.trainable = False
inp = layers.Input((IMG, IMG, 3)); x = aug(inp)
x = layers.Rescaling(1/127.5, offset=-1)(x)
x = base(x, training=False); x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x); out = layers.Dense(len(names), activation="softmax")(x)
model = models.Model(inp, out)
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=6)
base.trainable = True
for l in base.layers[:-30]: l.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=6)
model.save("plant_disease_model.keras"); json.dump(names, open("class_names.json", "w"))
