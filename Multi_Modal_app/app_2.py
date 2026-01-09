import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import tensorflow as tf
from keras.layers import TFSMLayer
from prophet import Prophet
import plotly.express as px
import pickle

# --- Load SavedModel using TFSMLayer ---
@st.cache_resource
def load_cnn_model():
    return TFSMLayer("level1_level2_model", call_endpoint="serving_default")

level1_level2_model = load_cnn_model()

# --- Load LabelEncoders ---
with open('lvl1_encoder.pkl', 'rb') as f:
    level1_encoder = pickle.load(f)
with open('lvl2_encoder.pkl', 'rb') as f:
    level2_encoder = pickle.load(f)

# --- Image Preprocessing ---
def preprocess_image(img, target_size=(128, 128)):
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img).astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# --- Blur Detection ---
def detect_blur(image: Image.Image, threshold=100.0):
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    label = "Blurry" if variance < threshold else "Not Blurry"
    return variance, label

# --- Prediction using signature inference ---
def predict_level1_level2(img):
    input_img = preprocess_image(img)
    input_tensor = tf.convert_to_tensor(input_img, dtype=tf.float32)

    preds = level1_level2_model(inputs=input_tensor)
    pred_level1 = preds["output_0"].numpy()
    pred_level2 = preds["output_1"].numpy()

    level1 = level1_encoder.inverse_transform([np.argmax(pred_level1[0])])[0]
    level2 = level2_encoder.inverse_transform([np.argmax(pred_level2[0])])[0]

    return {
        "Main Category (Level 1)": level1,
        "Subcategory (Level 2)": level2
    }

# --- Prophet Forecasting ---
@st.cache_resource
def run_prophet_forecast(sales_df, periods=30):
    model = Prophet()
    model.fit(sales_df)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast

# --- Streamlit UI ---
st.title("🛒 E-commerce Intelligence App")
st.markdown("This app classifies product images and forecasts demand using historical sales data.")

tab1, tab2 = st.tabs(["🖼️ Image Classification", "📈 Demand Forecasting"])

# --- Tab 1: Image Classification ---
with tab1:
    st.header("Product Image Classification")
    st.markdown("Upload a product image to classify its main and subcategory.")

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        try:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_column_width=True)

            # Blur Detection
            variance, blur_label = detect_blur(image)
            st.write(f"🔍 **Image Quality:** {blur_label} (Laplacian Variance: {variance:.2f})")
            if blur_label == "Blurry":
                st.warning("This image might be too blurry for accurate classification.")

            # Prediction
            result = predict_level1_level2(image)
            st.success(f"**Main Category (Level 1):** {result['Main Category (Level 1)']}")
            st.success(f"**Subcategory (Level 2):** {result['Subcategory (Level 2)']}")

            st.markdown("""
            #### What do these predictions mean?
            - **Level 1 (Main Category):** Broad categories like *Apparel*, *Footwear*, etc.
            - **Level 2 (Subcategory):** Specific product types like *Shirt*, *Jeans*, *Shoes*, etc.
            """)
        except Exception as e:
            st.error(f"❌ Error processing image: {e}")

# --- Tab 2: Demand Forecasting ---
with tab2:
    st.header("Demand Forecasting with Prophet")
    st.markdown("""
    Upload a CSV file with:
    - `ds` (date),
    - `y` (sales),
    - `Product_Category` (e.g., Electronics, Fashion, etc.)
    
    The app will forecast demand either for a selected category or the entire dataset.
    """)

    sales_file = st.file_uploader("Upload sales CSV", type=["csv"])

    if sales_file:
        try:
            sales_df = pd.read_csv(sales_file)

            required_cols = {'ds', 'y', 'Product_Category'}
            if not required_cols.issubset(sales_df.columns):
                st.error("CSV must contain 'ds', 'y', and 'Product_Category' columns.")
                st.stop()

            # Convert to datetime
            sales_df['ds'] = pd.to_datetime(sales_df['ds'])

            # --- Dropdown to select Product Category ---
            categories = ['All Products'] + sorted(sales_df['Product_Category'].unique().tolist())
            selected_category = st.selectbox("Select Product Category", categories)

            if selected_category != "All Products":
                sales_df = sales_df[sales_df['Product_Category'] == selected_category]
                if sales_df.empty:
                    st.error("No data available for the selected category.")
                    st.stop()

            # Grouping sales per day if multiple entries exist per day
            grouped_df = sales_df.groupby('ds', as_index=False).agg({'y': 'sum'})

            forecast = run_prophet_forecast(grouped_df, periods=30)

            fig = px.line(
                forecast,
                x='ds',
                y=['yhat', 'yhat_lower', 'yhat_upper'],
                title=f"📈 Forecasted Sales (Next 30 Days) - {selected_category}",
                labels={'ds': 'Date', 'value': 'Sales', 'variable': 'Forecast'}
            )
            st.plotly_chart(fig)

            total_sales = forecast.tail(30)['yhat'].sum()
            st.metric("Predicted Sales (Next 30 Days)", f"{int(total_sales)} units")

            if st.checkbox("Show Forecast Data"):
                st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(30))

            csv = forecast.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Forecast CSV", csv, "forecast.csv", "text/csv")

        except Exception as e:
            st.error(f"❌ Error processing forecast: {e}")

