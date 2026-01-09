import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import faiss
import pickle
from prophet import Prophet
import plotly.express as px

# =============================
# 1. Define Model Class
# =============================
class MultiHeadMobileNet(nn.Module):
    def __init__(self, base_model, in_features, n_master, n_sub):
        super().__init__()
        self.features = base_model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc_master = nn.Linear(in_features, n_master)
        self.fc_sub = nn.Linear(in_features, n_sub)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.flatten(x)
        master_out = self.fc_master(x)
        sub_out = self.fc_sub(x)
        return master_out, sub_out, x  # also return embeddings


# =============================
# 2. Load Model + Encoders + FAISS
# =============================
@st.cache_resource
def load_model_and_assets():
    # load label encoders
    with open("le_master.pkl", "rb") as f:
        le_master = pickle.load(f)
    with open("le_sub.pkl", "rb") as f:
        le_sub = pickle.load(f)

    n_master = len(le_master.classes_)
    n_sub = len(le_sub.classes_)

    # base model definition (same as training)
    from torchvision import models
    base_model = models.mobilenet_v2(pretrained=True)
    in_features = base_model.classifier[1].in_features

    # init multi-head model
    model = MultiHeadMobileNet(base_model, in_features, n_master, n_sub)
    model.load_state_dict(torch.load("multihead_mobilenet.pth", map_location="cpu"))
    model.eval()

    # load faiss index + image paths
    faiss_index = faiss.read_index("faiss_index.index")
    with open("image_paths.pkl", "rb") as f:
        image_paths = pickle.load(f)

    return model, le_master, le_sub, faiss_index, image_paths


model, le_master, le_sub, faiss_index, image_paths = load_model_and_assets()


# =============================
# 3. Preprocessing
# =============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


def preprocess_image(img):
    return transform(img).unsqueeze(0)


# =============================
# 4. Prediction + Similarity
# =============================
def classify_and_recommend(image, top_k=5):
    input_tensor = preprocess_image(image)

    with torch.no_grad():
        master_out, sub_out, embedding = model(input_tensor)

        master_idx = master_out.argmax(1).item()
        sub_idx = sub_out.argmax(1).item()

        master_label = le_master.inverse_transform([master_idx])[0]
        sub_label = le_sub.inverse_transform([sub_idx])[0]

        # similarity search
        embedding_np = embedding.cpu().numpy().astype("float32")
        distances, indices = faiss_index.search(embedding_np, top_k)
        similar_images = [image_paths[i] for i in indices[0]]

    return master_label, sub_label, similar_images


# =============================
# 5. Prophet Forecasting
# =============================
@st.cache_resource
def run_prophet_forecast(sales_df, periods=30):
    model = Prophet()
    model.fit(sales_df)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast


# =============================
# 6. Streamlit UI
# =============================
st.title("🛒 E-commerce Intelligence App")
st.markdown("This app classifies product images, recommends similar items, and forecasts demand.")

tab1, tab2 = st.tabs(["🖼️ Image Intelligence", "📈 Demand Forecasting"])

# --- Tab 1: Image Classification + Recommendation ---
with tab1:
    st.header("Product Image Classification & Recommendations")
    uploaded_file = st.file_uploader("Upload a product image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_column_width=True)

            master, sub, recommendations = classify_and_recommend(image)

            st.success(f"**Main Category:** {master}")
            st.success(f"**Subcategory:** {sub}")

            st.markdown("### 🔍 Similar Products")
            cols = st.columns(len(recommendations))
            for col, rec_path in zip(cols, recommendations):
                try:
                    rec_img = Image.open(rec_path).convert("RGB")
                    col.image(rec_img, use_column_width=True)
                except:
                    col.write(f"Image not found: {rec_path}")

        except Exception as e:
            st.error(f"❌ Error: {e}")

# --- Tab 2: Demand Forecasting ---
with tab2:
    st.header("Demand Forecasting with Prophet")
    st.markdown("""
    Upload a CSV file with:
    - `ds` (date),
    - `y` (sales),
    - `Product_Category` (category name)
    """)

    sales_file = st.file_uploader("Upload sales CSV", type=["csv"])

    if sales_file:
        try:
            sales_df = pd.read_csv(sales_file)

            required_cols = {'ds', 'y', 'Product_Category'}
            if not required_cols.issubset(sales_df.columns):
                st.error("CSV must contain 'ds', 'y', and 'Product_Category' columns.")
                st.stop()

            sales_df['ds'] = pd.to_datetime(sales_df['ds'])

            categories = ['All Products'] + sorted(sales_df['Product_Category'].unique().tolist())
            selected_category = st.selectbox("Select Product Category", categories)

            if selected_category != "All Products":
                sales_df = sales_df[sales_df['Product_Category'] == selected_category]
                if sales_df.empty:
                    st.error("No data available for the selected category.")
                    st.stop()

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
            st.error(f"❌ Error: {e}")
