
import os
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #F1F8E9;
}

h1, h2, h3 {
    color: #174B2B !important;
}

p, label {
    color: #294B32;
}

[data-testid="stSidebar"] {
    background-color: #E0EED8;
}

.stButton > button {
    background-color: #174B2B;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #2E7D32;
    color: white;
}

.sidebar-info {
    background-color: #174B2B;
    color: #FFFFFF;
    padding: 16px;
    border-radius: 12px;
    border-left: 5px solid #9ACB83;
    margin-top: 12px;
    margin-bottom: 12px;
    font-size: 14px;
    line-height: 1.6;
}

.sidebar-info strong {
    color: #D8F0C9;
}

.about-box {
    background-color: #E2F0D9;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #2E7D32;
    line-height: 1.7;
}

.about-box h3 {
    color: #174B2B !important;
}

.disclaimer-box {
    background-color: #FFF5D9;
    padding: 9px 16px;
    border-radius: 10px;
    border: 1px solid #E6CD83;
    border-left: 5px solid #B58A27;
    margin-top: 8px;
    margin-bottom: 12px;
}

.disclaimer-box h3 {
    color: #72551A !important;
    margin-top: 3px;
    margin-bottom: 5px;
}

.disclaimer-box p {
    color: #66521F !important;
    line-height: 1.4;
    margin: 4px 0;
}

.footer-text {
    text-align: center;
    color: #174B2B;
    font-weight: bold;
    padding: 12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------
IMAGE_SIZE = 128
CONFIDENCE_THRESHOLD = 0.60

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

# --------------------------------------------------
# DISEASE INFORMATION
# --------------------------------------------------
DISEASE_INFO = {
    "Cherry_(including_sour)___Powdery_mildew": (
        "Powdery Mildew",
        "A fungal disease that creates a white powder-like coating on leaves.",
        "Remove affected leaves, improve air circulation and avoid excessive moisture."
    ),
    "Cherry_(including_sour)___healthy": (
        "Healthy",
        "The leaf appears healthy with no detected disease symptoms.",
        "Continue regular watering, proper sunlight and routine plant care."
    ),
    "Pepper,_bell___Bacterial_spot": (
        "Bacterial Spot",
        "A bacterial disease that causes dark spots on leaves.",
        "Remove affected leaves, avoid overhead watering and maintain garden hygiene."
    ),
    "Pepper,_bell___healthy": (
        "Healthy",
        "The leaf appears healthy with no detected disease symptoms.",
        "Continue regular watering and provide sufficient sunlight."
    ),
    "Potato___Early_blight": (
        "Early Blight",
        "A fungal disease that causes brown spots, often with circular rings.",
        "Remove infected leaves, avoid wetting foliage and maintain proper spacing."
    ),
    "Potato___Late_blight": (
        "Late Blight",
        "A serious disease that causes dark, water-soaked patches on leaves.",
        "Remove infected plant material and seek expert advice for suitable treatment."
    ),
    "Potato___healthy": (
        "Healthy",
        "The leaf appears healthy with no detected disease symptoms.",
        "Maintain proper watering, sunlight and regular monitoring."
    ),
    "Strawberry___Leaf_scorch": (
        "Leaf Scorch",
        "A disease that produces reddish-purple spots and dried leaf areas.",
        "Remove affected leaves and maintain balanced watering and plant spacing."
    ),
    "Strawberry___healthy": (
        "Healthy",
        "The leaf appears healthy with no detected disease symptoms.",
        "Continue regular care and monitor the plant for changes."
    ),
    "Tomato___Bacterial_spot": (
        "Bacterial Spot",
        "A bacterial disease that causes small dark spots on leaves.",
        "Remove affected leaves and avoid overhead watering."
    ),
    "Tomato___Early_blight": (
        "Early Blight",
        "A fungal disease that produces brown spots with concentric rings.",
        "Remove infected leaves and improve air circulation around the plant."
    ),
    "Tomato___Late_blight": (
        "Late Blight",
        "A disease that causes dark, water-soaked lesions on leaves.",
        "Remove infected plant material and consult an agricultural expert."
    ),
    "Tomato___Leaf_Mold": (
        "Leaf Mold",
        "A fungal disease that may cause yellow patches and mold underneath leaves.",
        "Improve ventilation and avoid excessive humidity around plants."
    ),
    "Tomato___Septoria_leaf_spot": (
        "Septoria Leaf Spot",
        "A fungal disease that produces small circular spots on leaves.",
        "Remove infected leaves and avoid splashing water onto foliage."
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "Spider Mites",
        "Tiny pests that cause yellow speckling and damage to leaves.",
        "Inspect leaf undersides and seek expert advice about suitable pest control."
    ),
    "Tomato___Target_Spot": (
        "Target Spot",
        "A fungal disease that causes circular brown spots on leaves.",
        "Remove infected leaves and maintain good air circulation."
    ),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "Tomato Yellow Leaf Curl Virus",
        "A viral disease that causes yellowing, curling and stunted leaf growth.",
        "Remove affected plants where appropriate and manage whitefly populations."
    ),
    "Tomato___Tomato_mosaic_virus": (
        "Tomato Mosaic Virus",
        "A viral disease that may cause mottled leaves and uneven leaf coloring.",
        "Remove infected plants and clean gardening tools before reuse."
    ),
    "Tomato___healthy": (
        "Healthy",
        "The leaf appears healthy with no detected disease symptoms.",
        "Continue regular watering, sunlight and routine plant care."
    )
}

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------
@st.cache_resource
def load_model():
    possible_paths = [
        "Model/Plant_Disease_CNN_Best.keras",
        "model/Plant_Disease_CNN_Best.keras",
        "Plant_Disease_CNN_Best.keras"
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return tf.keras.models.load_model(path)

    for root, dirs, files in os.walk("."):
        if "Plant_Disease_CNN_Best.keras" in files:
            return tf.keras.models.load_model(
                os.path.join(root, "Plant_Disease_CNN_Best.keras")
            )

    raise FileNotFoundError(
        "Plant_Disease_CNN_Best.keras was not found. "
        "Please check the Model folder."
    )

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------
def get_display_name(class_name):
    if class_name not in DISEASE_INFO:
        return class_name.replace("_", " ")

    return DISEASE_INFO[class_name][0]


def get_disease_advice(class_name):
    if class_name in DISEASE_INFO:
        return DISEASE_INFO[class_name][1], DISEASE_INFO[class_name][2]

    return (
        "Information is not available.",
        "Please consult an agricultural expert."
    )


def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.markdown(
    "<h2>🌿 Plant Detection</h2>",
    unsafe_allow_html=True
)

st.sidebar.markdown("### 🍃 Supported Plants")

st.sidebar.markdown("""
- 🍒 Cherry
- 🫑 Pepper
- 🥔 Potato
- 🍓 Strawberry
- 🍅 Tomato
""")

st.sidebar.markdown("""
<div class="sidebar-info">
<strong>🌱 CNN Model Information</strong><br><br>
This application can identify <strong>19 classes</strong> of healthy and diseased leaves across five selected plants.<br><br>
🍃 Upload a clear leaf image to get started!
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.caption("🌻 Deep Learning Based Plant Classification")

# --------------------------------------------------
# MAIN HEADING
# --------------------------------------------------
st.markdown(
    "<h1 style='text-align:center;'>🌿 🍃 Plant Disease Detection 🍀 🌱</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<h4 style='text-align:center;color:#477A45;'>"
    "🌻 Smart Leaf Analysis & Disease Prediction 🌷"
    "</h4>",
    unsafe_allow_html=True
)

st.markdown("---")

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------
st.markdown("### 🍃 Upload Your Plant Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="🌱 Uploaded Leaf Image",
            use_container_width=True
        )

    with col2:
        st.markdown("### 🌿 Image Details")
        st.write(f"**Image Format:** {image.format or 'Image'}")
        st.write(f"**Image Size:** {image.size[0]} × {image.size[1]} pixels")
        st.write("**Model:** Convolutional Neural Network (CNN)")
        st.write("**Supported Classes:** 19")

    if st.button("🌿 Analyse Leaf Image", use_container_width=True):

        with st.spinner("🍃 Analysing your leaf image..."):

            processed_image = preprocess_image(image)
            predictions = model.predict(processed_image, verbose=0)[0]

            predicted_index = int(np.argmax(predictions))
            confidence = float(predictions[predicted_index])

            predicted_class = CLASS_NAMES[predicted_index]
            display_name = get_display_name(predicted_class)

            disease_description, care_advice = get_disease_advice(
                predicted_class
            )

        st.markdown("---")
        st.markdown("## 🌱 Prediction Results")

        if confidence < CONFIDENCE_THRESHOLD:
            st.warning(
                "⚠️ The model is not sufficiently confident about this "
                "prediction. Please upload a clearer image of a supported plant."
            )

        else:
            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.markdown("### 🍀 Predicted Class")
                st.success(display_name)

            with result_col2:
                st.markdown("### 📊 Prediction Confidence")
                st.metric(
                    label="Confidence Score",
                    value=f"{confidence * 100:.2f}%"
                )

            if "healthy" in predicted_class.lower():
                st.markdown("### 💚 Plant Health Status")
                st.success("🌿 The leaf is classified as Healthy!")

            else:
                st.markdown("### ⚠️ Plant Health Status")
                st.warning("Disease detected by the CNN model.")

            st.markdown("### 🌻 About the Prediction")
            st.write(disease_description)

            st.markdown("### 🌱 Suggested Care Measures")
            st.write(care_advice)

        # --------------------------------------------------
        # TOP 5 PREDICTIONS
        # --------------------------------------------------
        st.markdown("---")
        st.markdown("### 📈 Top 5 Prediction Probabilities")

        top_indices = np.argsort(predictions)[-5:][::-1]
        top_labels = [
            get_display_name(CLASS_NAMES[i])
            for i in top_indices
        ]
        top_values = [
            float(predictions[i]) * 100
            for i in top_indices
        ]

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.barh(
            top_labels[::-1],
            top_values[::-1],
            color="#228B22"
        )

        ax.set_xlabel("Confidence (%)")
        ax.set_title("Top 5 Predicted Classes")
        ax.set_xlim(0, 100)

        for index, value in enumerate(top_values[::-1]):
            ax.text(
                value + 1,
                index,
                f"{value:.2f}%",
                va="center"
            )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# --------------------------------------------------
# ABOUT PROJECT - COLLAPSIBLE SECTION
# --------------------------------------------------
st.markdown("---")

with st.expander("🌿 🍃 About the Project 🌱", expanded=False):

    st.markdown("""
    <div class='about-box'>

    <h3>🎯 Project Objective</h3>
    <p>To develop a Deep Learning-based image classification system that identifies healthy and diseased leaves of five selected plants.</p>

    <h3>🌱 Supported Plants</h3>
    <p>🍒 Cherry &nbsp; 🫑 Pepper &nbsp; 🥔 Potato &nbsp; 🍓 Strawberry &nbsp; 🍅 Tomato</p>

    <h3>💻 Technologies Used</h3>
    <p>Python • TensorFlow • Keras • Convolutional Neural Network (CNN) • NumPy • Matplotlib • Streamlit</p>

    <h3>⚙️ Project Workflow</h3>
    <p>Dataset Collection → Image Preprocessing → CNN Model Training → Model Evaluation → Disease Prediction</p>

    <h3>🚀 Future Scope</h3>
    <p>The project can be extended to support more plant species, additional diseases and mobile-based plant disease detection.</p>

    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# COMPACT DISCLAIMER
# --------------------------------------------------
st.markdown("""
<h3 style='color:#174B2B;'>⚠️ Important Disclaimer 🌿</h3>

<div class='disclaimer-box'>
<p>🌱 This application is developed for academic and educational purposes; predictions may not always be accurate.</p>
<p>🌻 Care suggestions are general guidance. Consult an agricultural expert before applying treatments or pesticides.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown(
    "<p class='footer-text'>"
    "🌿 BCA AI & DS | Deep Learning & CNN Project 🌱"
    "</p>",
    unsafe_allow_html=True
)
