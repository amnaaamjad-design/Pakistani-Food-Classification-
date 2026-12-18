import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Pakistani Food Classifier",
    page_icon="🍛",
    layout="centered"
)

# Model settings
IMG_SIZE = (224, 224)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "final_pakistani_food_model.keras"
    )

@st.cache_data
def load_classes():
    with open("food_class_names.json", "r") as f:
        return json.load(f)

# Load model and classes
try:
    model = load_model()
    class_names = load_classes()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# App interface
st.title("🍛 Pakistani Food Classifier")
st.write(
    "Upload a Pakistani food image and let AI identify it."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Food Image",
        use_container_width=True
    )

    if st.button("Identify Food", type="primary"):

        with st.spinner("AI is analyzing your food..."):

            resized_image = image.resize(IMG_SIZE)

            img_array = np.array(
                resized_image,
                dtype=np.float32
            )

            img_array = np.expand_dims(img_array, axis=0)

            # Model prediction
            predictions = model.predict(
                img_array,
                verbose=0
            )[0]

            top_indices = np.argsort(predictions)[-3:][::-1]

        st.success("Food Identification Complete!")

        best_index = top_indices[0]

        st.subheader(
            f"Predicted Food: {class_names[best_index]}"
        )

        st.metric(
            "Confidence",
            f"{predictions[best_index] * 100:.2f}%"
        )

        st.subheader("Top 3 Predictions")

        for index in top_indices:
            st.write(
                f"**{class_names[index]}** — "
                f"{predictions[index] * 100:.2f}%"
            )
            st.progress(float(predictions[index]))
