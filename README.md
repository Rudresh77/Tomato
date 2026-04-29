# Tomato Leaf Disease Diagnostic Web Application

This application uses a deep learning model (CNN) to diagnose diseases in tomato leaves from images. It also provides visual explanations using Grad-CAM and treatment advice fetched from a Supabase database.

## Prerequisites

1.  **Python 3.8+**
2.  **Google Cloud Vision API**: You need a service account JSON key.
3.  **Supabase**: A Supabase project with a `treatments` table containing `disease_name` and `treatment` columns.

## Setup Instructions

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Configure Secrets**:
    Open `.streamlit/secrets.toml` and fill in your credentials:
    - `GOOGLE_APPLICATION_CREDENTIALS_JSON`: The full JSON content of your Google Cloud service account key.
    - `SUPABASE_URL`: Your Supabase project URL.
    - `SUPABASE_KEY`: Your Supabase anon/public key.

3.  **Run the App**:
    ```bash
    streamlit run app.py
    ```

## Features

- **Real-time Diagnosis**: Predicts one of 10 tomato leaf conditions.
- **Image Validation**: Ensures only valid plant/tomato images are processed using Google Vision API.
- **Explainable AI (XAI)**: Generates a Grad-CAM heatmap to show which parts of the leaf influenced the AI's decision.
- **Treatment Advice**: Dynamically fetches treatment protocols based on the diagnosis.
- **Mobile First**: Optimized for mobile browser usage.
