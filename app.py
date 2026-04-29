import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os
import json
from google.cloud import vision
from google.oauth2 import service_account
from supabase import create_client, Client

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Tomato Leaf Doctor",
    page_icon="🍅",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    /* Hide Streamlit default UI elements */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Global styling */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Hero Title */
    .hero-title {
        font-size: 3.5rem;
        font-weight: 900;
        text-align: center;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #C0392B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    /* Subtitle */
    .hero-subtitle {
        text-align: center;
        font-size: 1.1rem;
        color: #A0AEC0;
        margin-bottom: 2.5rem;
        font-weight: 300;
    }
    
    /* Metric/Result Card */
    .result-card {
        background-color: #1E1E24;
        border-radius: 12px;
        padding: 20px 25px;
        margin-top: 15px;
        margin-bottom: 10px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.5);
        border-left: 6px solid #FF6B6B;
        transition: transform 0.2s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
    }
    .result-healthy {
        border-left: 6px solid #2ECC71 !important;
    }
    
    /* Instructions */
    .step-card {
        background-color: #1A1A20;
        padding: 20px 15px;
        border-radius: 12px;
        text-align: center;
        height: 100%;
        border: 1px solid #2D3748;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
    }
    .step-icon {
        font-size: 2.5rem;
        margin-bottom: 12px;
    }
    .step-card h4 {
        margin-bottom: 8px;
        color: #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

# --- CONSTANTS ---
MODEL_PATH = "model/custom_tomato_disease_model3.h5"
CLASS_NAMES = [
    "Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_Late_blight",
    "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot", 
    "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato_Target_Spot",
    "Tomato_Tomato_YellowLeaf_Curl_Virus", "Tomato_Tomato_mosaic_virus",
    "Tomato_healthy"
]

# --- CACHED RESOURCES ---

@st.cache_resource
def load_disease_model():
    """Load the pre-trained Keras model."""
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    else:
        st.error(f"Model file not found at {MODEL_PATH}")
        return None

@st.cache_resource
def get_vision_client():
    """Initialize Google Cloud Vision Client using secrets."""
    try:
        creds_info = json.loads(st.secrets["GOOGLE_APPLICATION_CREDENTIALS_JSON"])
        credentials = service_account.Credentials.from_service_account_info(creds_info)
        return vision.ImageAnnotatorClient(credentials=credentials)
    except Exception as e:
        st.warning(f"Google Vision API not configured correctly: {e}")
        return None

@st.cache_resource
def get_supabase_client():
    """Initialize Supabase Client."""
    try:
        url = st.secrets["SUPABASE_URL"]
        key = st.secrets["SUPABASE_KEY"]
        return create_client(url, key)
    except Exception as e:
        st.warning(f"Supabase not configured correctly: {e}")
        return None

# --- UTILITY FUNCTIONS ---

def validate_image_with_vision(image_bytes, vision_client):
    """Validate if the image is a plant/tomato using Google Vision API."""
    if not vision_client:
        return True, "Vision API not configured, skipping validation."
    
    image = vision.Image(content=image_bytes)
    response = vision_client.label_detection(image=image)
    labels = [label.description.lower() for label in response.label_annotations]
    
    tomato_keywords = {"tomato", "solanum", "nightshade"}
    plant_keywords = {"plant", "leaf", "crop", "vegetation", "flora"}
    pathology_keywords = {"disease", "blight", "spot", "mold", "pathology"}
    
    labels_str = " ".join(labels)
    is_tomato = any(kw in labels_str for kw in tomato_keywords)
    is_leaf = any(kw in labels_str for kw in plant_keywords)
    is_pathology = any(kw in labels_str for kw in pathology_keywords)
    
    # Accept if it's explicitly a tomato, OR if it's any leaf/plant, OR if it shows pathology
    if is_tomato or is_leaf or is_pathology:
        return True, "Image validated successfully."
    else:
        return False, f"Image rejected. Please upload a clear picture of a leaf. Detected labels: {', '.join(labels[:5])}"

def preprocess_image(image):
    """Preprocess image for CNN prediction."""
    img = image.convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img).astype(np.float32) / 255.0
    
    # Gamma Correction (Gamma = 0.6 if avg brightness > 0.75)
    avg_brightness = np.mean(img_array)
    if avg_brightness > 0.75:
        gamma = 0.6
        img_array = np.power(img_array, gamma)
        
    img_tensor = np.expand_dims(img_array, axis=0)
    return img_tensor, img_array

def generate_gradcam_overlay(img_tensor, cnn_model, alpha=0.4):
    """Generates XAI heatmap dynamically, supporting nested Functional models."""
    import tensorflow as tf
    import cv2
    import numpy as np

    # 1. Unwrap nested models (e.g., MobileNetV2 base) if present
    target_model = cnn_model
    for layer in cnn_model.layers:
        if isinstance(layer, tf.keras.Model): 
            target_model = layer
            break
            
    # 2. Find the last Conv2D layer inside the unwrapped model
    last_conv_layer_name = None
    for layer in reversed(target_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer_name = layer.name
            break
            
    if not last_conv_layer_name:
        return img_tensor[0]

    # 3. Create the gradient model mapping inputs to the final conv layer and final output
    grad_model = tf.keras.models.Model(
        inputs=target_model.inputs,
        outputs=[target_model.get_layer(last_conv_layer_name).output, cnn_model.layers[-1].output]
    )
    
    # 4. Calculate gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()
    
    # 5. Overlay on original image
    img = img_tensor[0]
    img_uint8 = np.uint8(255 * img)
    heatmap_uint8 = np.uint8(255 * heatmap)
    
    heatmap_resized = cv2.resize(heatmap_uint8, (img.shape[1], img.shape[0]))
    heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    superimposed = cv2.addWeighted(img_uint8, 1 - alpha, heatmap_color, alpha, 0)
    return superimposed

def get_treatment(disease_name, supabase_client):
    """Fetch treatment from Supabase."""
    if not supabase_client:
        return "Treatment database not connected."
    
    try:
        response = supabase_client.table("diseases").select("treatment_recommendation").eq("disease_name", disease_name).execute()
        if response.data:
            return response.data[0]["treatment_recommendation"]
        else:
            return "No treatment found for this disease in our database."
    except Exception as e:
        return f"Error fetching treatment: {e}"

# --- UI LAYOUT ---

st.markdown('<div class="hero-title">🍅 Tomato Doctor AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Instant, accurate disease diagnosis and treatment protocols for your crops.</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Drop a clear photo of a single tomato leaf here...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Loading Assets
    with st.spinner("Initializing system..."):
        model = load_disease_model()
        vision_client = get_vision_client()
        supabase_client = get_supabase_client()

    if model is not None:
        image = Image.open(uploaded_file)
        
        # 2. Image Validation
        with st.spinner("Validating leaf image..."):
            img_bytes = uploaded_file.getvalue()
            is_valid, message = validate_image_with_vision(img_bytes, vision_client)
        
        if not is_valid:
            st.error(message)
        else:
            # 3. Preprocessing & Prediction
            with st.spinner("Analyzing leaf pathology..."):
                img_tensor, img_array_normalized = preprocess_image(image)
                preds = model.predict(img_tensor)
                class_idx = np.argmax(preds[0])
                confidence = preds[0][class_idx]
                disease_name = CLASS_NAMES[class_idx]
            
            # Display Diagnosis
            clean_name = disease_name.replace("_", " ").replace("Tomato", "").strip()
            is_healthy = "healthy" in clean_name.lower()
            card_class = "result-card result-healthy" if is_healthy else "result-card"
            color = "#2ECC71" if is_healthy else "#FF6B6B"
            
            st.markdown(f"""
            <div class="{card_class}">
                <h2 style="margin-top: 0; color: {color};">{clean_name}</h2>
                <p style="margin-bottom: 5px; font-size: 1rem; color: #CBD5E0;">Confidence Score: <b style="color: white;">{confidence:.2%}</b></p>
            </div>
            """, unsafe_allow_html=True)
            st.progress(float(confidence))
            st.divider()

            # 4. Grad-CAM Explainability
            with st.spinner("Generating visual explanation..."):
                try:
                    overlay_img = generate_gradcam_overlay(img_tensor, model)
                except Exception as e:
                    overlay_img = None
                    st.warning(f"Could not generate heatmap: {e}")

            # 5. Display Images Side-by-Side
            col1, col2 = st.columns(2)
            with col1:
                st.image(img_array_normalized, caption="Original Image", use_container_width=True)
            with col2:
                if overlay_img is not None:
                    st.image(overlay_img, caption="Grad-CAM Diagnostic Heatmap", use_container_width=True)

            # 6. Treatment Retrieval
            if confidence >= 0.50:
                with st.spinner("Retrieving treatment protocol..."):
                    treatment_info = get_treatment(disease_name, supabase_client)
                st.info(f"**Treatment Advice:**\n\n{treatment_info}")
            else:
                st.warning("⚠️ **Weak Signal:** Confidence is too low. Please retake the photo in better lighting or from a different angle.")

else:
    # Landing State
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👋 Welcome! Please upload an image above to begin the AI analysis.")
    
    st.markdown("<h3 style='text-align: center; margin-top: 3rem; margin-bottom: 1.5rem; color: #E2E8F0;'>How It Works</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="step-card">
            <div class="step-icon">📸</div>
            <h4>1. Upload</h4>
            <p style="font-size: 0.9rem; color: #A0AEC0;">Take a clear picture of the affected leaf.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="step-card">
            <div class="step-icon">🧠</div>
            <h4>2. Analyze</h4>
            <p style="font-size: 0.9rem; color: #A0AEC0;">Our CNN model identifies the exact disease.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown("""
        <div class="step-card">
            <div class="step-icon">💊</div>
            <h4>3. Treat</h4>
            <p style="font-size: 0.9rem; color: #A0AEC0;">Get immediate, actionable treatment steps.</p>
        </div>
        """, unsafe_allow_html=True)
