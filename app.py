
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image
from pathlib import Path

# PAGE SETTINGS
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

# DESIGN AND COLOURS
st.markdown("""
<style>
.stApp {
    background-color: #EAF3E7;
}
h1, h2, h3 {
    color: #174B2B !important;
}
p, label {
    color: #365B3C;
}
[data-testid="stSidebar"] {
    background-color: #D6E8D2;
}
div[data-testid="stMetric"] {
    background-color: #F8FCF6;
    padding: 15px;
    border-radius: 12px;
    border-left: 4px solid #245C35;
}
.stButton > button {
    background-color: #174B2B;
    color: white;
    border-radius: 10px;
    border: none;
}
.stButton > button:hover {
    background-color: #28643A;
    color: white;
}
div[data-testid="stFileUploader"] {
    background-color: #F8FCF6;
    border-radius: 12px;
    padding: 12px;
}
</style>
""", unsafe_allow_html=True)

# MODEL SETTINGS
BASE_DIR = Path(__file__).resolve().parent
EXPECTED_MODEL_PATH = BASE_DIR / "Model" / "Plant_Disease_CNN_Best.keras"
IMAGE_SIZE = 128
CONFIDENCE_THRESHOLD = 0.60

# FIND MODEL FILE AUTOMATICALLY
def find_model_path():
    if EXPECTED_MODEL_PATH.is_file():
        return EXPECTED_MODEL_PATH

    for file_path in BASE_DIR.rglob("*"):
        if (
            file_path.is_file()
            and file_path.name.lower() == "plant_disease_cnn_best.keras"
        ):
            return file_path

    return None

# LOAD TRAINED MODEL
@st.cache_resource
def load_model():
    model_path = find_model_path()

    if model_path is None:
        st.error(
            "Trained model file not found. Please check that "
            "Plant_Disease_CNN_Best.keras is uploaded to GitHub."
        )
        st.write("Expected location:", str(EXPECTED_MODEL_PATH))
        st.stop()

    return tf.keras.models.load_model(model_path)

CLASS_NAMES = [
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

# DISEASE INFORMATION
DISEASE_INFO = {
    "Powdery_mildew": (
        "Powdery Mildew",
        "A fungal disease that creates white powder-like patches on leaves.",
        "Remove affected leaves, improve air circulation and avoid overhead watering."
    ),
    "Bacterial_spot": (
        "Bacterial Spot",
        "A bacterial disease that causes dark spots on leaves.",
        "Remove infected leaves, avoid wetting foliage and use clean gardening tools."
    ),
    "Early_blight": (
        "Early Blight",
        "A fungal disease that causes brown spots and yellowing on leaves.",
        "Remove affected leaves, maintain plant spacing and avoid overhead watering."
    ),
    "Late_blight": (
        "Late Blight",
        "A serious disease that causes dark patches on leaves.",
        "Remove infected plant material and seek appropriate agricultural guidance."
    ),
    "Leaf_scorch": (
        "Leaf Scorch",
        "A condition that causes brown, dry or scorched areas on leaves.",
        "Maintain suitable watering and remove severely affected leaves."
    ),
    "Leaf_Mold": (
        "Leaf Mold",
        "A fungal disease that commonly affects tomato leaves.",
        "Improve ventilation, avoid excess moisture and remove infected leaves."
    ),
    "Septoria_leaf_spot": (
        "Septoria Leaf Spot",
        "A fungal disease that produces small circular spots on leaves.",
        "Remove infected leaves, keep foliage dry and maintain good spacing."
    ),
    "Spider_mites": (
        "Spider Mites",
        "Tiny pests that damage leaves and may cause yellow or spotted areas.",
        "Inspect leaf undersides and seek suitable pest-control guidance."
    ),
    "Target_Spot": (
        "Target Spot",
        "A fungal disease that creates circular spots on leaves.",
        "Remove affected leaves and improve air circulation around the plant."
    ),
    "Tomato_Yellow_Leaf_Curl_Virus": (
        "Tomato Yellow Leaf Curl Virus",
        "A viral disease that causes yellowing, curling and stunted growth.",
        "Remove infected plants when advised and manage whitefly populations."
    ),
    "Tomato_mosaic_virus": (
        "Tomato Mosaic Virus",
        "A viral disease that can cause mottled and distorted leaves.",
        "Remove infected plant material and disinfect gardening tools."
    )
}

# DISPLAY NAME
def get_display_name(class_name):
    plant, disease = class_name.split("___")
    plant = plant.replace("_", " ").replace(",", "")
    if disease == "healthy":
        return plant, "Healthy"
    disease_name = disease.replace("_", " ").replace(" Two spotted", "")
    return plant, disease_name

# DISEASE ADVICE
def get_disease_advice(class_name):
    if "healthy" in class_name:
        return (
            "Healthy",
            "The leaf appears healthy according to the model.",
            "Continue proper watering, sunlight and regular plant care."
        )

    for key, info in DISEASE_INFO.items():
        if key in class_name:
            return info

    return (
        "Disease Detected",
        "The model has identified a possible plant disease.",
        "Inspect the plant carefully and consult an agricultural expert."
    )

# IMAGE PREPROCESSING
def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

# SIDEBAR
st.sidebar.title("🌿 Plant Disease Detection")
st.sidebar.markdown("### Supported Plants")
st.sidebar.write("🍒 Cherry")
st.sidebar.write("🫑 Pepper")
st.sidebar.write("🥔 Potato")
st.sidebar.write("🍓 Strawberry")
st.sidebar.write("🍅 Tomato")
st.sidebar.divider()
st.sidebar.info("This CNN model predicts 19 disease and healthy classes.")

# MAIN HEADING
st.markdown("""
<h1 style='text-align:center; color:#174B2B; font-size:42px;'>
🌿 🍃 Plant Disease Detection 🍀 🌱
</h1>
<h4 style='text-align:center; color:#28643A;'>
🌻 Smart Leaf Analysis & Disease Prediction 🌷
</h4>
<p style='text-align:center; font-size:17px;'>
Upload a plant leaf image and discover its health status
with the power of Deep Learning. 🌱
</p>
""", unsafe_allow_html=True)

st.divider()

# TABS
tab1, tab2, tab3 = st.tabs([
    "🌱 Disease Detection",
    "📖 About Project",
    "⚠️ Disclaimer"
])

# DISEASE DETECTION TAB
with tab1:
    st.subheader("🍃 Upload a Leaf Image")

    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Uploaded Leaf Image",
                use_container_width=True
            )

        with col2:
            st.markdown("### 🌿 Ready for Analysis")
            st.write("Your image has been uploaded successfully.")
            st.write("Click below to predict the plant disease.")

        if st.button("🌱 Detect Plant Disease", use_container_width=True):
            try:
                with st.spinner("Analysing your leaf image..."):
                    model = load_model()
                    input_image = preprocess_image(image)
                    predictions = model.predict(input_image, verbose=0)[0]

                    predicted_index = int(np.argmax(predictions))
                    confidence = float(predictions[predicted_index])
                    predicted_class = CLASS_NAMES[predicted_index]

                    plant, disease = get_display_name(predicted_class)
                    title, description, advice = get_disease_advice(predicted_class)

                st.divider()
                st.markdown(
                    "<h2 style='color:#174B2B;'>🌿 Prediction Results 🍃</h2>",
                    unsafe_allow_html=True
                )

                if confidence < CONFIDENCE_THRESHOLD:
                    st.warning(
                        "The prediction has low confidence. Please upload a clear image "
                        "of a supported plant leaf for another prediction."
                    )

                st.markdown(
                    f"<h3 style='color:#174B2B;'>🌱 {plant} — {disease} 🍀</h3>",
                    unsafe_allow_html=True
                )

                metric1, metric2 = st.columns(2)

                with metric1:
                    st.metric("Prediction Confidence", f"{confidence * 100:.2f}%")

                with metric2:
                    st.metric(
                        "Plant Health",
                        "Healthy" if "healthy" in predicted_class else "Disease Detected"
                    )

                st.markdown("### 🔍 About the Prediction")
                st.write(description)

                st.markdown("### 🌼 Suggested Care Measures")
                st.success(advice)

                # TOP 5 PREDICTIONS
                st.markdown("### 📊 Top 5 Predictions")

                top_indices = np.argsort(predictions)[-5:][::-1]
                top_names = [
                    get_display_name(CLASS_NAMES[i])[1]
                    for i in top_indices
                ]
                top_values = [
                    float(predictions[i] * 100)
                    for i in top_indices
                ]

                fig, ax = plt.subplots(figsize=(9, 4))
                ax.barh(top_names[::-1], top_values[::-1])
                ax.set_xlabel("Confidence (%)")
                ax.set_xlim(0, 100)
                ax.set_title("Top 5 Model Predictions")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            except Exception as error:
                st.error(f"Something went wrong: {error}")

    else:
        st.info("🌱 Please upload a leaf image to begin disease detection.")

# ABOUT PROJECT TAB
with tab2:
    st.markdown("## 🌿 About the Project")

    st.write(
        "Plant Disease Detection using CNN is a Deep Learning project "
        "designed to identify plant leaf diseases from uploaded images."
    )

    st.markdown("### 🎯 Project Objective")
    st.write(
        "To develop an image classification system that can recognise "
        "healthy and diseased leaves of five selected plants."
    )

    st.markdown("### 🌱 Supported Plants")
    st.write("Cherry, Pepper, Potato, Strawberry and Tomato.")

    st.markdown("### 💻 Technologies Used")
    st.write(
        "- Python\n"
        "- TensorFlow and Keras\n"
        "- Convolutional Neural Network (CNN)\n"
        "- NumPy and Matplotlib\n"
        "- Streamlit"
    )

    st.markdown("### ⚙️ Project Workflow")
    st.write(
        "Dataset Collection → Image Preprocessing → CNN Model Training "
        "→ Model Evaluation → Disease Prediction"
    )

    st.markdown("### 🚀 Future Scope")
    st.write(
        "The project can be extended to support more plant species, "
        "additional diseases and mobile-based plant disease detection."
    )

# DISCLAIMER TAB
with tab3:
    st.header("⚠️ Disclaimer")

    st.info(
        "🌱 This application is developed for academic and educational purposes."
    )

    st.write(
        "🍃 Predictions use a CNN model trained on 19 classes from five selected plants "
        "and may not always be accurate."
    )

    st.write(
        "🌿 Care suggestions are general guidance, not professional agricultural advice."
    )

    st.write(
        "🌻 Consult an agricultural expert before applying treatments or pesticides."
    )

# FOOTER
st.divider()
st.markdown(
    "<p style='text-align:center; color:#365B3C;'>"
    "🌿 Plant Disease Detection | CNN Deep Learning Project 🌱"
    "</p>",
    unsafe_allow_html=True
)
