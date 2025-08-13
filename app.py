# app.py

import os
from pathlib import Path
from typing import List

from PIL import Image
import streamlit as st

# -----------------------------
# Basic config
# -----------------------------
st.set_page_config(
    page_title="Beijing Air Quality – CMP7005",
    layout="wide"
)

# Use current working directory so it runs from VS Code easily
BASE_DIR = Path.cwd()
OUTPUT_DIR = BASE_DIR / "Output"

# -----------------------------
# Helpers
# -----------------------------
def load_image_safe(path: Path):
    try:
        if path.exists():
            return Image.open(path)
    except Exception:
        pass
    return None

def show_image_grid(paths: List[Path], n_cols: int = 3, captions: List[str] | None = None):
    """Display existing images in a grid; skip missing ones silently."""
    existing = []
    for p in paths:
        img = load_image_safe(p)
        if img is not None:
            existing.append((p.name, img))
    if not existing:
        st.info("No images found in the Output folder for this section.")
        return
    for i in range(0, len(existing), n_cols):
        cols = st.columns(n_cols)
        for j, (name, img) in enumerate(existing[i:i+n_cols]):
            cap = captions[i+j] if captions and i+j < len(captions) else name
            with cols[j]:
                st.image(img, caption=cap, use_container_width=True)

def hr():
    st.markdown("---")

# ---------------------------------
# Sidebar Navigation
# ---------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Main",
        "Data handling & Preprocessing",
        "Exploratory Data Analysis",
        "Model Development",
    ],
    index=0
)

# =================================
# 1) MAIN PAGE
# =================================
if page == "Main":
    st.title("Beijing Air Quality Analysis")
    st.subheader("CMP7005 – Programming for Data Analysis")

    st.markdown(
        """
This application demonstrates a complete end-to-end workflow for multi-station air quality analysis.

**Pages**
- **Data handling & Preprocessing**: fixed dataset overview (size, schema, station coverage).
- **Exploratory Data Analysis (EDA)**: figures summarising distributions, temporal patterns, station contrasts, and relationships.
- **Model Development**: figures from a multi-class classification model (12 stations).

Note: This app does not read any dataset or metrics files. It only displays the static details you supplied and images from the local `Output/` folder.
        """
    )
    hr()
    st.markdown("**Folder expectation**")
    st.code(
        f"{BASE_DIR.name}/\n"
        "├─ app.py\n"
        "└─ Output/\n"
        "   ├─ 1.png ... 12.png   (EDA figures)\n"
        "   └─ 13.png ... 15.png  (Model figures)",
        language="text"
    )

# =================================
# 2) DATA HANDLING & PREPROCESSING
# =================================
elif page == "Data handling & Preprocessing":
    st.title("Data handling & Preprocessing")

    left, right = st.columns(2)

    with left:
        st.markdown("#### Dataset Structure")
        st.code(
            "Total records: 420768, Columns: 18\n"
            "Columns: ['No', 'year', 'month', 'day', 'hour', 'PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'wd', 'WSPM', 'station']",
            language="text"
        )

        st.markdown("#### Data Types")
        st.code(
            " No           int64\n"
            "year         int64\n"
            "month        int64\n"
            "day          int64\n"
            "hour         int64\n"
            "PM2.5      float64\n"
            "PM10       float64\n"
            "SO2        float64\n"
            "NO2        float64\n"
            "CO         float64\n"
            "O3         float64\n"
            "TEMP       float64\n"
            "PRES       float64\n"
            "DEWP       float64\n"
            "RAIN       float64\n"
            "wd          object\n"
            "WSPM       float64\n"
            "station     object\n"
            "dtype: object",
            language="text"
        )

    with right:
        st.markdown("#### Stations")
        st.code(
            "['Wanliu' 'Shunyi' 'Changping' 'Gucheng' 'Wanshouxigong' 'Nongzhanguan'\n"
            " 'Aotizhongxin' 'Tiantan' 'Guanyuan' 'Dingling' 'Huairou' 'Dongsi']",
            language="text"
        )

        st.markdown("#### Records per Station")
        st.code(
            " station\n"
            "Wanliu           35064\n"
            "Shunyi           35064\n"
            "Changping        35064\n"
            "Gucheng          35064\n"
            "Wanshouxigong    35064\n"
            "Nongzhanguan     35064\n"
            "Aotizhongxin     35064\n"
            "Tiantan          35064\n"
            "Guanyuan         35064\n"
            "Dingling         35064\n"
            "Huairou          35064\n"
            "Dongsi           35064\n"
            "Name: count, dtype: int64",
            language="text"
        )

    hr()
    st.markdown("#### Preprocessing summary")
    st.markdown(
        """
- De-duplication and numeric type coercion.
- Station-wise forward/backward fill, then station/global medians for gaps.
- Wind direction imputed by station mode, then global mode.
- Time features derived: hour-of-day, day-of-week, month, year.
- Outliers assessed via IQR; no global winsorization applied in the EDA figures.
        """
    )

# =================================
# 3) EXPLORATORY DATA ANALYSIS
# =================================
elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis (EDA)")

    st.markdown(
        """
Techniques included:
- Histograms (and log-histograms) of pollutant distributions.
- Boxplots and outlier shares for comparative dispersion.
- Temporal structure: representative time series, monthly and diurnal profiles.
- Heatmaps: month–hour and year–month means.
- Bivariate relations: hexbin plots vs meteorology; wind effects via polar/bar views.
- Correlation heatmap for pollutants and meteorological variables.
        """
    )
    hr()
    st.markdown("#### EDA Figures (1–12)")
    eda_paths = [OUTPUT_DIR / f"{i}.png" for i in range(1, 13)]
    show_image_grid(eda_paths, n_cols=3)

# =================================
# 4) MODEL DEVELOPMENT
# =================================
elif page == "Model Development":
    st.title("Model Development")

    st.markdown(
        """
A multi-class classifier (12 classes = stations) is trained using gradient boosting (e.g., XGBoost).  
Features combine pollutant levels, meteorology, cyclic encodings (hour/month), and ratios (e.g., PM2.5/PM10, O3/NO2).  
Evaluation uses Accuracy, Macro-F1, LogLoss, and one-vs-rest ROC / Precision-Recall diagnostics.
        """
    )
    hr()
    st.markdown("#### Model Figures (13–15)")
    model_paths = [OUTPUT_DIR / f"{i}.png" for i in range(13, 16)]
    show_image_grid(model_paths, n_cols=3)

    st.markdown(
        """
Brief interpretation:
- Confusion matrix often shows uneven separability across stations; background/suburban sites may achieve higher recall.
- ROC and Precision-Recall curves vary by class, reflecting overlap in pollutant–meteorology signatures.
- Further gains typically require refined temporal/spatial features and tuned hyperparameters.
        """
    )
