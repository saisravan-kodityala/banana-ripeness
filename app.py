import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import joblib
from PIL import Image

# ================= LOAD MODELS =================
@st.cache_resource
def load_cnn():
    return tf.keras.models.load_model("banana_ripeness_final_model.keras")

@st.cache_resource
def load_rf():
    return joblib.load("banana_random_forest_model.pkl")

cnn_model = load_cnn()
rf_model = load_rf()

class_names = ["overripe","ripe","rotten","unripe"]

# ================= DAYS LOGIC =================
def estimate_days_left(stage):
    if stage == "unripe":
        return "Approximately 5 - 7 days left"
    elif stage == "ripe":
        return "Approximately 2 - 4 days left"
    elif stage == "overripe":
        return "Likely 0 - 2 days left"
    else:
        return "Banana already spoiled"

# ================= PREDICTION FUNCTION =================
def predict(image):

    img_rgb = image.convert("RGB")
    img_resized = img_rgb.resize((224,224))

    # ---------- DL ----------
    arr = np.array(img_resized)            # DO NOT DIVIDE
    arr = np.expand_dims(arr, axis=0)

    preds = cnn_model.predict(arr)
    dl_idx = np.argmax(preds)
    dl_class = class_names[dl_idx]
    dl_conf = float(np.max(preds))

    # ---------- ML ----------
    img_bgr = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist([hsv],[0,1,2],None,[8,8,8],[0,180,0,256,0,256])
    hist = cv2.normalize(hist,hist).flatten().reshape(1,-1)

    ml_probs = rf_model.predict_proba(hist)[0]
    ml_classes = rf_model.classes_

    aligned = np.zeros(len(class_names))
    for i, cls in enumerate(ml_classes):
        idx = int(cls) if not isinstance(cls,str) else class_names.index(cls)
        aligned[idx] = ml_probs[i]

    ml_idx = np.argmax(aligned)
    ml_final = class_names[ml_idx]
    ml_conf = float(np.max(aligned))

    # ---------- SMART ENSEMBLE ----------
    # Case 1: If ML is highly confident rotten/overripe → TRUST ML
    if (ml_final in ["rotten","overripe"]) and (ml_conf >= 0.65):
        final_stage = ml_final
        note = "Models disagreed — ML highly confident, ML trusted"

    # Case 2: If DL is extremely confident → trust DL
    elif dl_conf >= 0.93:
        final_stage = dl_class
        note = "Models disagreed — DL very confident, DL trusted"

    # Case 3: Normal ensemble
    else:
        ensemble = 0.55 * preds[0] + 0.45 * aligned
        final_stage = class_names[np.argmax(ensemble)]

        if final_stage == dl_class and final_stage == ml_final:
            note = "Both models agreed"
        elif final_stage == dl_class:
            note = "Ensemble favored Deep Learning"
        else:
            note = "Ensemble favored Machine Learning"

    return {
        "final": final_stage,
        "cnn_conf": round(dl_conf*100,2),
        "ml": ml_final,
        "note": note,
        "days": estimate_days_left(final_stage)
    }

# ================= UI =================
st.title("🍌 Banana Ripeness & Days to Death Detector")
st.write("Upload a banana image to analyze ripeness using **Deep Learning + Machine Learning Ensemble**")

file = st.file_uploader("Upload Banana Image", type=["jpg","png","jpeg"])

if file:
    img = Image.open(file)
    st.image(img, caption="Uploaded Image", width=300)

    st.write("Analyzing...")
    result = predict(img)

    st.success(f"### Final Prediction: **{result['final'].upper()}**")
    st.write(f"**CNN Confidence:** {result['cnn_conf']} %")
    st.write(f"**ML Prediction:** {result['ml']}")
    st.info(f"📆 **Days Left:** {result['days']}")
    st.write(f"🧠 **Decision Note:** {result['note']}")
