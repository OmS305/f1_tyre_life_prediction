import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="F1 Tyre Life Prediction",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #E10600;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Load models function
@st.cache_resource
def load_models():
    """Load the trained model and scaler"""
    try:
        model = joblib.load('data/processed/final_model.pkl')
        scaler = joblib.load('data/processed/final_scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        st.error("❌ Model files not found! Please run 'python main.py' first to train the model.")
        return None, None

@st.cache_data(show_spinner=False)
def load_raw_dataset(path: str = 'data/raw/ml_summary_all_years.csv') -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        st.error("❌ Raw dataset not found at 'data/raw/ml_summary_all_years.csv'.")
        return pd.DataFrame()

def make_prediction(model, scaler, features_dict):
    """Make a prediction using the model and scaler with safe column alignment."""
    try:
        # Identify expected feature set from the scaler
        if hasattr(scaler, 'feature_names_in_'):
            expected_cols = list(scaler.feature_names_in_)
        else:
            # Fallback: use provided dict keys order
            expected_cols = list(features_dict.keys())

        # Create a zero-initialized row with expected columns
        aligned = {col: 0.0 for col in expected_cols}

        # Populate numeric/base features when present in expected columns
        for key, val in features_dict.items():
            if key in aligned:
                aligned[key] = float(val)

        # Handle compound dummy columns robustly
        # If the app passed explicit one-hot keys, the above loop filled them.
        # Additionally, ensure only one compound dummy is 1 if exists in expected.
        compound_cols = [c for c in expected_cols if c.startswith('Compound_')]
        if compound_cols:
            # Normalize any small numeric noise and enforce 0/1
            for c in compound_cols:
                aligned[c] = 1.0 if bool(aligned.get(c, 0.0)) else 0.0

        # Build the single-row DataFrame in correct column order
        df_aligned = pd.DataFrame([[aligned[c] for c in expected_cols]], columns=expected_cols)

        # Scale and predict
        df_scaled = pd.DataFrame(scaler.transform(df_aligned), columns=expected_cols)
        prediction = model.predict(df_scaled)[0]

        # Ensure positive integer-ish laps
        return max(1, int(round(float(prediction))))
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🏎️ F1 Tyre Life Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Explore EDA and get predictions for tyre life</p>', unsafe_allow_html=True)

    # Load resources
    model, scaler = load_models()
    raw_df = load_raw_dataset()

    if model is None or scaler is None:
        st.stop()

    tab_eda, tab_predict = st.tabs(["📊 EDA", "🎯 Predict"])

    # EDA TAB
    with tab_eda:
        if raw_df.empty:
            st.info("Dataset not available to display EDA.")
        else:
            st.subheader("Data Preview")
            st.caption(f"Shape: {raw_df.shape[0]:,} rows × {raw_df.shape[1]:,} columns")
            st.dataframe(raw_df.head(20), use_container_width=True)

            st.markdown("---")
            st.subheader("Key Metrics (Tyre Life)")
            if 'TyreLife' in raw_df.columns:
                tl = raw_df['TyreLife'].dropna()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Mean", f"{tl.mean():.2f} laps")
                c2.metric("Median", f"{tl.median():.0f} laps")
                c3.metric("Std Dev", f"{tl.std():.2f}")
                c4.metric("Max", f"{tl.max():.0f} laps")
            else:
                st.info("Column 'TyreLife' not found.")

            st.markdown("---")
            st.subheader("Counts by Tyre Compound")
            if 'Compound' in raw_df.columns:
                try:
                    counts = raw_df['Compound'].fillna('Unknown').value_counts().reset_index()
                    counts.columns = ['Compound', 'Count']
                    fig, ax = plt.subplots(figsize=(7, 3.5))
                    sns.barplot(data=counts, x='Compound', y='Count', ax=ax, color="#E10600")
                    ax.set_xlabel('Compound')
                    ax.set_ylabel('Count')
                    ax.bar_label(ax.containers[0], fmt='%d')
                    st.pyplot(fig, clear_figure=True)
                except Exception:
                    st.info("Could not render counts by compound.")
            else:
                st.info("Column 'Compound' not found.")

            st.markdown("---")
            st.subheader("Tyre Life by Compound (Boxplot)")
            if {'TyreLife','Compound'}.issubset(raw_df.columns):
                try:
                    fig, ax = plt.subplots(figsize=(7, 3.5))
                    sns.boxplot(data=raw_df.dropna(subset=['TyreLife','Compound']), x='Compound', y='TyreLife', ax=ax)
                    ax.set_xlabel('Compound')
                    ax.set_ylabel('Tyre Life (laps)')
                    st.pyplot(fig, clear_figure=True)
                except Exception:
                    st.info("Could not render boxplot.")
            else:
                st.info("Need both 'TyreLife' and 'Compound' columns.")

            st.markdown("---")
            st.subheader("Relationships (with Trendlines)")
            rel_pairs = [
                ('TrackTemp', 'TyreLife'),
                ('AirTemp', 'TyreLife'),
                ('Humidity', 'TyreLife')
            ]
            for xcol, ycol in rel_pairs:
                if {xcol, ycol}.issubset(raw_df.columns):
                    try:
                        fig, ax = plt.subplots(figsize=(6.5, 3.5))
                        sns.regplot(
                            data=raw_df.dropna(subset=[xcol, ycol]),
                            x=xcol, y=ycol, scatter_kws={'alpha':0.3, 's':15},
                            line_kws={'color':'#E10600'}
                        )
                        ax.set_ylabel('Tyre Life (laps)')
                        st.pyplot(fig, clear_figure=True)
                    except Exception:
                        st.info(f"Could not render {xcol} vs {ycol} plot.")

    # PREDICT TAB
    with tab_predict:
        # Sidebar for input specific to prediction
        with st.sidebar:
            st.header("🔧 Input Parameters")
            st.markdown("---")

            st.subheader("🌤️ Weather Conditions")
            air_temp = st.slider("Air Temperature (°C)", 15.0, 50.0, 28.0, 0.5)
            track_temp = st.slider("Track Temperature (°C)", 20.0, 60.0, 35.0, 0.5)
            humidity = st.slider("Humidity (%)", 0.0, 100.0, 50.0, 1.0)
            wind_speed = st.slider("Wind Speed (km/h)", 0.0, 20.0, 1.5, 0.1)
            rainfall = st.checkbox("Rainfall", value=False)

            st.markdown("---")

            st.subheader("🏁 Track & Tyre Information")
            compound = st.selectbox("Tyre Compound", ["MEDIUM", "SOFT", "HARD", "INTERMEDIATE", "WET"], index=0)
            lap_number = st.number_input("Current Lap Number", min_value=1, max_value=100, value=1, step=1)

            st.markdown("---")
            with st.expander("ℹ️ About the Model"):
                st.info("""
                This model predicts tyre life based on weather, track temperature,
                tyre compound, and current lap number.
                """)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.header("📊 Current Conditions")
            conditions = pd.DataFrame({
                "Parameter": [
                    "🌡️ Air Temperature",
                    "🔥 Track Temperature",
                    "💨 Humidity",
                    "🌪️ Wind Speed",
                    "🌧️ Rainfall",
                    "🔵 Tyre Compound",
                    "🏁 Lap Number"
                ],
                "Value": [
                    f"{air_temp} °C",
                    f"{track_temp} °C",
                    f"{humidity}%",
                    f"{wind_speed} km/h",
                    "Yes" if rainfall else "No",
                    compound,
                    f"Lap {lap_number}"
                ]
            })
            st.dataframe(conditions, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.header("📈 Model Insights")
            try:
                if hasattr(model, 'feature_importances_'):
                    feature_names = ['TrackTemp', 'AirTemp', 'Humidity', 'WindSpeed', 'Rainfall', 'LapNumber', 
                                     'Compound_MEDIUM', 'Compound_SOFT', 'Compound_HARD', 'Compound_INTERMEDIATE']
                    importances = model.feature_importances_[:len(feature_names)]
                    importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values('Importance', ascending=True)
                    st.bar_chart(importance_df.set_index('Feature'))
            except Exception:
                st.info("Feature importance visualization available for tree-based models")

        with col2:
            st.header("🎯 Prediction")
            features_dict = {
                'TrackTemp': track_temp,
                'AirTemp': air_temp,
                'Humidity': humidity,
                'WindSpeed': wind_speed,
                'Rainfall': 1.0 if rainfall else 0.0,
                'LapNumber': float(lap_number),
                'Compound_MEDIUM': 1.0 if compound == "MEDIUM" else 0.0,
                'Compound_SOFT': 1.0 if compound == "SOFT" else 0.0,
                'Compound_HARD': 1.0 if compound == "HARD" else 0.0,
                'Compound_INTERMEDIATE': 1.0 if compound == "INTERMEDIATE" else 0.0
            }

            if st.button("🔮 Predict Tyre Life", type="primary", use_container_width=True):
                with st.spinner("Calculating prediction..."):
                    prediction = make_prediction(model, scaler, features_dict)
                if prediction:
                    st.markdown(f"""
                    <div class="prediction-box">
                        <h2 style="margin: 0;">Predicted Tyre Life</h2>
                        <h1 style="font-size: 4rem; margin: 1rem 0;">{prediction}</h1>
                        <h3 style="margin: 0;">Laps</h3>
                    </div>
                    """, unsafe_allow_html=True)

                    st.info(f"💡 Expected tyre life: **{prediction} laps**.")
                    if prediction < 10:
                        st.warning("⚠️ Low expected tyre life. Consider an early pit stop.")
                    elif prediction < 20:
                        st.info("ℹ️ Monitor tyres and prepare for a pit stop soon.")
                    else:
                        st.success("✅ Tyres are performing well.")

                    current_lap = lap_number
                    suggested_pit_lap = max(current_lap + 1, current_lap + (prediction * 0.7))
                    st.metric(label="Suggested Pit Stop Window", value=f"Lap {int(suggested_pit_lap)} ± 2")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>Built with ❤️ using Streamlit and Machine Learning</p>
        <p><small>Disclaimer: This is a predictive model and should not be used as the sole basis for race strategy decisions.</small></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Debug information (expandable)
    with st.expander("🔍 Debug Information"):
        st.write(f"Model type: {type(model).__name__}")

if __name__ == "__main__":
    main()

