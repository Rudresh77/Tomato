# Product Requirements Document (PRD)
**Product Name:** Tomato Leaf Disease Diagnostic Web Application
**Target Platform:** Mobile-responsive Web App (Streamlit)
**Target Agent:** Antigravity (AI Coding Assistant)

## 1. Product Overview
The goal is to develop a lightweight, mobile-first web application that allows farmers to diagnose tomato leaf diseases in real-time. The application will validate user-uploaded images, pass them through a custom-trained Convolutional Neural Network (CNN), visually explain the diagnosis using Grad-CAM heatmaps, and retrieve actionable treatment advice from a cloud database.

## 2. Technology Stack
* **Frontend & Routing:** Streamlit (Python)
* **Deep Learning Framework:** TensorFlow / Keras
* **Image Processing:** OpenCV (`opencv-python-headless`), Pillow, NumPy
* **External APIs:** * Google Cloud Vision API (for strict image validation)
    * Supabase (for database retrieval of treatments)

## 3. File & Directory Architecture
The agent must establish the following project structure:
```text
Tomato/
├── app.py                            # Main application entry point
├── requirements.txt                  # Dependency list
├── .streamlit/
│   └── secrets.toml                  # Streamlit secrets (Supabase/Google credentials)
└── model/
    └── custom_tomato_disease_model3.keras  # The pre-trained CNN model
```

## 4. Core Features & Functional Requirements

### 4.1. Application Initialization & Caching
* **Requirement:** The application must load heavy assets only once upon startup to ensure fast mobile performance.
* **Implementation Directive:** Use Streamlit's `@st.cache_resource` decorator to load the Keras model, initialize the Supabase client, and initialize the Google Vision client.

### 4.2. Image Upload & Pre-Validation (Google Vision API)
* **Requirement:** Prevent "Garbage In, Garbage Out". The app must reject images that are not related to plants or tomatoes.
* **Implementation Directive:** * Accept `.jpg`, `.jpeg`, and `.png` file uploads.
    * Send the uploaded image bytes to `vision.ImageAnnotatorClient().label_detection()`.
    * **Validation Logic:** The image is ACCEPTED if the labels contain tomato-specific keywords ("tomato", "solanum", "nightshade") OR if it contains both general plant keywords ("plant", "leaf", "crop") AND pathology keywords ("disease", "blight", "spot", "mold"). Otherwise, REJECT with a Streamlit error message and halt execution.

### 4.3. Image Preprocessing & CNN Prediction
* **Requirement:** Process the image exactly as the model was trained.
* **Implementation Directive:**
    * Resize image to `(224, 224)`.
    * Convert to array and normalize pixels by dividing by `255.0`.
    * Apply Gamma Correction (Gamma = 0.6) ONLY IF the average brightness of the image array exceeds `0.75`.
    * Expand dimensions to `(1, 224, 224, 3)`.
    * Pass the tensor to the loaded Keras model to predict the class index and extract the confidence percentage.
    * Map the index to the 10 predefined classes (e.g., `Tomato_Bacterial_spot`, `Tomato_healthy`).

### 4.4. Explainable AI (XAI) - Grad-CAM Generation
* **Requirement:** Build trust by showing the farmer exactly which part of the leaf triggered the disease classification.
* **Implementation Directive:**
    * Dynamically locate the last `Conv2D` layer in the Keras model.
    * Calculate the gradient of the predicted class with respect to the feature map of that layer.
    * Generate a heatmap array, apply Keras/OpenCV `COLORMAP_JET`.
    * Overlay the heatmap onto the original image at 40% opacity (Alpha = 0.4).

### 4.5. Dynamic Treatment Retrieval (Supabase)
* **Requirement:** Fetch the correct treatment protocol based on the prediction.
* **Implementation Directive:**
    * If prediction confidence is < 50%, return a "Weak Signal / Retake Photo" message instead of a database query.
    * Query the Supabase table named `treatments`.
    * Filter where the `disease_name` column equals the model's predicted class string.
    * Extract the string from the `treatment` column. Handle connection errors gracefully.

## 5. User Interface (UI) Requirements
* **Theme:** Centered layout, mobile-friendly.
* **Header:** App title and short instructions.
* **Loading State:** Display a Streamlit spinner ("Analyzing leaf...") during API calls and model inference.
* **Results Display:** * Use `st.success` for the Diagnosis name (clean string, replace underscores with spaces).
    * Use `st.progress` or a metric to display the Confidence Score.
    * Use `st.columns(2)` to display the Original Image side-by-side with the Grad-CAM Heatmap image.
    * Use `st.info` or `st.warning` to prominently display the fetched Treatment instructions below the images.
