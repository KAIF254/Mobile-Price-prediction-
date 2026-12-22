import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AI Mobile Phone Price Prediction System",
    page_icon="📱",
    layout="wide",
)

@st.cache_resource
def load_artifact():
    return joblib.load("mobile_price_model.pkl")

@st.cache_data
def load_dataset():
    return pd.read_csv("mobile_data.csv")

def price_category(price: float) -> str:
    if price < 15000:
        return "Budget"
    if price < 40000:
        return "Mid-range"
    return "Premium"

artifact = load_artifact()
df = load_dataset()
pipeline = artifact["pipeline"]
best_model_name = artifact["best_model_name"]
metrics = artifact["metrics"]
opts = artifact["feature_options"]

st.title("📱 AI-Based Mobile Phone Price Prediction System")
st.caption(
    "Educational ML estimate based on a synthetic dataset (mobile_data.csv). "
    "This is NOT an actual live market or retail price."
)

tab_pred, tab_eval, tab_about = st.tabs(["Price Predictor", "Model Comparison", "About Project"])

with tab_pred:
    col_form, col_out = st.columns([1.15, 1])

    with col_form:
        st.subheader("Enter Mobile Specifications")
        brand = st.selectbox("1. Brand name", opts["brand"])
        c1, c2 = st.columns(2)
        with c1:
            ram_gb = st.selectbox("2. RAM (GB)", opts["ram_gb"], index=2)
            battery_mah = st.selectbox("4. Battery capacity (mAh)", opts["battery_mah"], index=2)
            rear_camera_mp = st.number_input("6. Rear camera (MP)", min_value=8, max_value=200, value=50, step=2)
            support_5g = st.selectbox("9. 5G support", opts["support_5g"])
        with c2:
            storage_gb = st.selectbox("3. Internal storage (GB)", opts["storage_gb"], index=1)
            screen_size_in = st.number_input("5. Screen size (inches)", min_value=4.7, max_value=7.5, value=6.67, step=0.1)
            front_camera_mp = st.number_input("7. Front camera (MP)", min_value=5, max_value=64, value=16, step=1)
            os_name = st.selectbox("10. Operating system", opts["os"])

        processor = st.selectbox("8. Processor category", opts["processor"])
        refresh_rate_hz = st.selectbox("11. Refresh rate (Hz)", opts["refresh_rate_hz"], index=2)

        predict_btn = st.button("Predict Estimated Price", type="primary", use_container_width=True)

    with col_out:
        st.subheader("Prediction Result")
        if predict_btn:
            input_df = pd.DataFrame([{
                "brand": brand,
                "ram_gb": ram_gb,
                "storage_gb": storage_gb,
                "battery_mah": battery_mah,
                "screen_size_in": screen_size_in,
                "rear_camera_mp": rear_camera_mp,
                "front_camera_mp": front_camera_mp,
                "processor": processor,
                "support_5g": support_5g,
                "os": os_name,
                "refresh_rate_hz": refresh_rate_hz,
            }])

            pred_price = float(pipeline.predict(input_df)[0])
            tier = price_category(pred_price)

            m1, m2 = st.columns(2)
            m1.metric("Estimated Price (INR)", f"₹{pred_price:,.0f}")
            m2.metric("Price Category", tier)

            st.info(
                f"Model used: **{best_model_name}**. "
                "Predictions are estimates learned from synthetic training data and have limitations."
            )

            st.markdown("**Selected Specifications**")
            st.dataframe(input_df.T.rename(columns={0: "Value"}), use_container_width=True)

            fig, ax = plt.subplots(figsize=(6, 3.2))
            avg_by_brand = df.groupby("brand")["price_inr"].mean().sort_values()
            colors = ["#4C78A8" if b != brand else "#E45756" for b in avg_by_brand.index]
            ax.barh(avg_by_brand.index, avg_by_brand.values, color=colors)
            ax.axvline(pred_price, color="#111111", linestyle="--", label="Your Prediction")
            ax.set_xlabel("Average Dataset Price (₹)")
            ax.set_title("Brand Average vs. Your Estimated Price")
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.write("Adjust the specifications on the left and click **Predict Estimated Price**.")

with tab_eval:
    st.subheader("Model Evaluation Metrics")
    metrics_df = pd.DataFrame(metrics).T.rename(columns={
        "mae": "MAE (₹)",
        "mse": "MSE",
        "rmse": "RMSE (₹)",
        "r2": "R² Score",
    })
    st.dataframe(metrics_df, use_container_width=True)
    st.write(f"**Selected Best Model:** {best_model_name} (lowest test RMSE).")

with tab_about:
    st.subheader("About This Project")
    st.write(
        "Individual B.Tech CSE AI/ML project built with Python, Pandas, NumPy, Scikit-learn, "
        "Matplotlib, and Streamlit. Uses a leakage-free preprocessing pipeline (`ColumnTransformer` + `Pipeline`)."
    )
    st.warning(
        "Disclaimer: `mobile_data.csv` is a synthetic educational dataset. "
        "Do not use predicted values as real-world retail or resale quotes."
    )
