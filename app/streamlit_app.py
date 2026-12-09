import os
from io import BytesIO
from datetime import datetime, date
from xml.sax.saxutils import escape

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="RideTrack | Bike Demand Prediction System",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# THEME
# =====================================================

st.markdown(
    """
    <style>
    :root {
        --deep: #1C211F;
        --slate: #303934;
        --muted: #52615A;
        --lime: #8DBD43;
        --soft-lime: #B8DB79;
        --off-white: #F3F4EE;
    }

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: var(--deep);
        color: var(--off-white);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #303934 0%, #252D28 100%);
        border-right: 1px solid #65775F;
    }

    [data-testid="stSidebar"] * {
        color: var(--off-white);
    }

    h1, h2, h3, h4, p, label, li, span {
        color: var(--off-white);
    }

    .main-title {
        color: var(--soft-lime);
        font-size: 2.45rem;
        line-height: 1.15;
        font-weight: 800;
        letter-spacing: -1.2px;
        margin-bottom: 8px;
    }

    .subtitle {
        color: #C5CEC5;
        font-size: 1rem;
        line-height: 1.6;
        margin-bottom: 18px;
    }

    .section-heading {
        color: var(--soft-lime);
        font-size: 1.45rem;
        font-weight: 750;
        margin: 12px 0 8px 0;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #394638, #2A332E);
        border: 1px solid #65775F;
        border-top: 3px solid var(--lime);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.12);
    }

    [data-testid="stMetricLabel"] {
        color: var(--soft-lime) !important;
        font-weight: 650;
    }

    [data-testid="stMetricValue"] {
        color: var(--off-white) !important;
        font-weight: 750;
    }

    .stTextInput input,
    .stNumberInput input,
    .stDateInput input {
        background: #303934 !important;
        color: var(--off-white) !important;
        border: 1px solid #65775F !important;
        border-radius: 9px !important;
    }

    div[data-baseweb="select"] > div {
        background: #303934 !important;
        border-color: #65775F !important;
        color: var(--off-white) !important;
        border-radius: 9px !important;
    }

    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
        background: var(--soft-lime) !important;
        border-color: var(--soft-lime) !important;
    }

    [data-testid="stSlider"] [data-testid="stTickBar"] {
        background: var(--lime) !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        background: linear-gradient(110deg, #8DBD43, #B8DB79);
        color: #1C211F !important;
        border: 1px solid #B8DB79;
        border-radius: 10px;
        font-weight: 800;
        min-height: 44px;
        box-shadow: 0 4px 14px rgba(141, 189, 67, 0.22);
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #C8E995;
        color: #1C211F !important;
        border-color: #C8E995;
        box-shadow: 0 5px 18px rgba(184, 219, 121, 0.30);
        transform: translateY(-1px);
    }

    .stButton > button:focus,
    .stDownloadButton > button:focus {
        color: #1C211F !important;
        border-color: #B8DB79 !important;
    }

    [data-testid="stExpander"] {
        background: #303934;
        border: 1px solid #65775F;
        border-radius: 11px;
    }

    [data-testid="stExpander"] summary:hover {
        color: var(--soft-lime) !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #65775F;
        border-radius: 10px;
        overflow: hidden;
    }

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    hr {
        border-color: #65775F;
    }

    .result-panel {
        background: linear-gradient(120deg, #303934, #394638);
        border: 1px solid #8DBD43;
        border-left: 5px solid #B8DB79;
        border-radius: 13px;
        padding: 17px 20px;
        margin: 10px 0 16px 0;
    }

    .result-label {
        color: #B8DB79;
        font-size: 0.8rem;
        font-weight: 800;
        letter-spacing: 1.2px;
        text-transform: uppercase;
    }

    .result-value {
        color: #F3F4EE;
        font-size: 2rem;
        font-weight: 850;
        margin-top: 3px;
    }

    .important-note {
        background: #F1F3ED;
        border-left: 5px solid #8DBD43;
        border-radius: 9px;
        padding: 16px 19px;
        margin-top: 12px;
        color: #1C211F !important;
    }

    .important-note strong,
    .important-note p {
        color: #1C211F !important;
    }

    .important-note p {
        margin: 6px 0 0 0;
        line-height: 1.55;
    }

    #MainMenu, footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# LOAD TRAINED MODEL
# =====================================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "models",
    "bike_sharing_model.pkl"
)

# Latest measured results from the notebook's held-out test set.
MODEL_METRICS = {
    "MAE": 202.6556,
    "RMSE": 306.8144,
    "R2": 0.7498
}


@st.cache_resource
def load_model():
    saved_model = joblib.load(MODEL_PATH)
    return (
        saved_model["model"],
        saved_model["imputer"],
        saved_model["feature_columns"]
    )


try:
    model, imputer, feature_columns = load_model()
except Exception as error:
    st.error(
        f"Unable to load the trained model. Check the model path and file. "
        f"Details: {error}"
    )
    st.stop()


# =====================================================
# FEATURE REASONS FOR THE PDF
# =====================================================

FEATURE_REASONS = {
    "Hour": "Captures hourly usage patterns, including commuting and leisure demand.",
    "Temperature(°C)": "Represents thermal conditions that may influence cycling comfort.",
    "Humidity(%)": "Represents atmospheric moisture and outdoor comfort.",
    "Wind speed (m/s)": "Captures wind conditions that may affect cycling conditions.",
    "Visibility (10m)": "Represents visibility and general outdoor conditions.",
    "Dew point temperature(°C)": "Adds information about atmospheric moisture.",
    "Solar Radiation (MJ/m2)": "Represents sunlight conditions that may influence outdoor activity.",
    "Rainfall(mm)": "Captures rainfall, which may influence willingness to cycle.",
    "Snowfall (cm)": "Represents snow conditions that may affect bike usage.",
    "Seasons": "Captures seasonal differences in bike rental demand.",
    "Holiday": "Distinguishes holidays from non-holidays.",
    "Functioning Day": "Identifies whether the bike-sharing service is operating.",
    "Year": "Captures year-related changes represented in the training data.",
    "Month": "Captures monthly and seasonal demand patterns.",
    "Day": "Represents the day within the month.",
    "DayOfWeek": "Captures differences between weekdays and weekends.",
    "Time Period": "Groups hours into broader parts of the day."
}


# =====================================================
# PDF REPORT GENERATOR
# =====================================================

def generate_prediction_pdf(result, fitted_model, saved_feature_columns):
    """Create a concise report with an explicit two-page maximum."""
    from reportlab.platypus import PageBreak, KeepTogether

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=25 * mm,
        bottomMargin=20 * mm,
        title="Bike Sharing Demand Prediction Report",
        author="Bike Sharing Demand Prediction System"
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CompactTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=19, leading=23, alignment=TA_LEFT,
        textColor=colors.HexColor("#1C211F"), spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "CompactSubtitle", parent=styles["BodyText"], fontSize=8.5,
        leading=11, textColor=colors.HexColor("#52615A"), spaceAfter=7
    )
    section_style = ParagraphStyle(
        "CompactSection", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11, leading=13, textColor=colors.HexColor("#52615A"),
        spaceBefore=8, spaceAfter=5, keepWithNext=True
    )
    cell_style = ParagraphStyle(
        "CompactCell", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=7.5, leading=9, textColor=colors.HexColor("#303934")
    )
    header_style = ParagraphStyle(
        "CompactHeader", parent=cell_style, fontName="Helvetica-Bold",
        textColor=colors.HexColor("#B8DB79")
    )

    def draw_page(canvas, doc):
        canvas.saveState()
        page_width, page_height = A4
        canvas.setFillColor(colors.HexColor("#1C211F"))
        canvas.rect(0, page_height - 18 * mm, page_width, 18 * mm, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor("#8DBD43"))
        canvas.rect(0, page_height - 18 * mm, 4 * mm, 18 * mm, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor("#B8DB79"))
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(16 * mm, page_height - 11 * mm, "Ride Track  /  PREDICTION REPORT")
        canvas.setStrokeColor(colors.HexColor("#8DBD43"))
        canvas.line(16 * mm, 15 * mm, page_width - 16 * mm, 15 * mm)
        canvas.setFillColor(colors.HexColor("#52615A"))
        canvas.setFont("Helvetica", 7)
        canvas.drawString(16 * mm, 9.5 * mm, "Bike Sharing Demand Prediction | Random Forest")
        canvas.drawRightString(page_width - 16 * mm, 9.5 * mm, f"Page {doc.page} of 2")
        canvas.restoreState()

    inputs = result["input_data"]
    prediction = int(result["prediction"])
    date_text = f"{int(inputs['Year'])}-{int(inputs['Month']):02d}-{int(inputs['Day']):02d}"
    elements = [Spacer(1, 2 * mm), Paragraph("Bike Sharing Demand Prediction", title_style),
                Paragraph("Concise report of the generated hourly rental estimate.", subtitle_style),
                Paragraph("1. Prediction Summary", section_style)]

    summary = [
        [Paragraph("DETAIL", header_style), Paragraph("RESULT", header_style)],
        ["Estimated demand", f"{prediction:,} bike rentals"],
        ["Date and hour", f"{date_text} at {int(inputs['Hour']):02d}:00"],
        ["Season / holiday", f"{inputs['Seasons']} / {inputs['Holiday']}"],
        ["Functioning day", str(inputs['Functioning Day'])],
        ["Generated", str(result.get("timestamp", "-"))]
    ]
    summary_table = Table(summary, colWidths=[48 * mm, 112 * mm], repeatRows=1)
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#303934")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F1F3ED")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1C211F")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C2BA")),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
    ]))
    elements.append(summary_table)

    elements.append(Paragraph("2. Prediction Inputs", section_style))
    input_rows = [[Paragraph("INPUT", header_style), Paragraph("VALUE", header_style)]]
    for feature, value in inputs.items():
        input_rows.append([Paragraph(escape(str(feature)), cell_style),
                           Paragraph(escape(str(value)), cell_style)])
    input_table = Table(input_rows, colWidths=[62 * mm, 98 * mm], repeatRows=1)
    input_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#303934")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F1F3ED")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B8C2BA")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3)
    ]))
    elements.append(input_table)

    # Keep the model summary on a dedicated second page; omit lengthy
    # feature-importance and per-feature explanation tables from this report.
    elements.extend([PageBreak(), Spacer(1, 2 * mm),
                     Paragraph("Model Performance", title_style),
                     Paragraph("Evaluation results on the held-out chronological test set.", subtitle_style),
                     Paragraph("3. Model Information", section_style)])
    model_rows = [
        [Paragraph("MODEL DETAIL", header_style), Paragraph("VALUE", header_style)],
        ["Algorithm", "Random Forest Regressor"],
        ["Learning type", "Supervised machine learning"],
        ["Prediction task", "Hourly bike rental count (regression)"],
        ["Training / testing records", "7,008 / 1,752"],
        ["Encoded model features", str(len(saved_feature_columns))]
    ]
    model_table = Table(model_rows, colWidths=[62 * mm, 98 * mm], repeatRows=1)
    model_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#303934")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F1F3ED")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C2BA")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6)
    ]))
    elements.append(model_table)

    elements.append(Paragraph("4. Test-set Evaluation", section_style))
    metric_rows = [
        [Paragraph("METRIC", header_style), Paragraph("RESULT", header_style),
         Paragraph("INTERPRETATION", header_style)],
        ["R² score", f"{MODEL_METRICS['R2']:.4f}", "Explained variation in demand"],
        ["MAE", f"{MODEL_METRICS['MAE']:.2f} bikes", "Average absolute prediction error"],
        ["RMSE", f"{MODEL_METRICS['RMSE']:.2f} bikes", "Penalizes larger prediction errors"]
    ]
    metric_table = Table(metric_rows, colWidths=[32 * mm, 38 * mm, 90 * mm], repeatRows=1)
    metric_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#303934")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F1F3ED")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C2BA")),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
    ]))
    elements.append(metric_table)

    elements.append(Spacer(1, 12 * mm))
    note_style = ParagraphStyle(
        "ReportNote", parent=cell_style, fontSize=8, leading=12,
        textColor=colors.HexColor("#1C211F")
    )
    note = Table([[Paragraph(
        "<b>Important note:</b> This prediction is a machine-learning estimate, "
        "not a guaranteed rental count. The evaluation metrics summarize "
        "performance on a held-out test dataset; individual predictions may "
        "differ from actual demand. For a non-functioning day, the system "
        "applies the dataset-supported rule and returns zero rentals.", note_style
    )]], colWidths=[160 * mm])
    note.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EAF2DC")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#8DBD43")),
        ("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor("#8DBD43")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9)
    ]))
    elements.append(note)

    document.build(elements, onFirstPage=draw_page, onLaterPages=draw_page)
    buffer.seek(0)
    return buffer.getvalue()


# =====================================================
# APP HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🚲 Ride Track Prediction</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">An intelligent machine learning system '
    'for predicting hourly bike rental demand using weather, '
    'time and seasonal information.</div>',
    unsafe_allow_html=True
)
st.divider()


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown(
    """
    <div style="padding:8px 0 14px 0;">
        <div style="font-size:27px;font-weight:850;color:#B8DB79;">
            🚲 BikeDemand
        </div>
        <div style="font-size:13px;color:#D0D9CE;">
            PREDICTION SYSTEM
        </div>
        <div style="height:3px;width:55px;background:#8DBD43;
                    border-radius:5px;margin-top:12px;"></div>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    ["Predict Demand", "About the Model"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Random Forest Regression")


# =====================================================
# PAGE 1: PREDICT DEMAND
# =====================================================

if page == "Predict Demand":

    st.markdown(
        '<div class="section-heading">Prediction Details</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Enter the environmental and time-related details "
        "to estimate the number of rented bikes."
    )

    st.subheader("📅 Date and Time")
    date_col, hour_col = st.columns(2)

    with date_col:
        selected_date = st.date_input(
            "Select Date",
            value=date(2018, 6, 15),
            min_value=date(2017, 1, 1),
            max_value=date(2018, 12, 31)
        )

    with hour_col:
        hour = st.slider(
            "Hour of the Day",
            min_value=0,
            max_value=23,
            value=9,
            help="0 represents midnight and 23 represents 11 PM."
        )

    st.subheader("🌤️ Weather Conditions")
    col1, col2, col3 = st.columns(3)

    with col1:
        temperature = st.number_input(
            "Temperature (°C)",
            min_value=-30.0,
            max_value=50.0,
            value=15.0,
            step=0.5
        )
        humidity = st.slider("Humidity (%)", 0, 100, 50)
        wind_speed = st.number_input(
            "Wind Speed (m/s)",
            min_value=0.0,
            max_value=100.0,
            value=1.0,
            step=0.1
        )

    with col2:
        visibility = st.number_input(
            "Visibility (10m)",
            min_value=0,
            max_value=2000,
            value=1000,
            step=10
        )
        dew_point = st.number_input(
            "Dew Point Temperature (°C)",
            min_value=-50.0,
            max_value=50.0,
            value=5.0,
            step=0.5
        )
        solar_radiation = st.number_input(
            "Solar Radiation (MJ/m²)",
            min_value=0.0,
            max_value=10.0,
            value=0.5,
            step=0.1
        )

    with col3:
        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=1000.0,
            value=0.0,
            step=0.1
        )
        snowfall = st.number_input(
            "Snowfall (cm)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1
        )

    st.subheader("🌿 Seasonal and Operational Details")
    season_col, holiday_col, functioning_col = st.columns(3)

    with season_col:
        season = st.selectbox(
            "Season",
            ["Spring", "Summer", "Autumn", "Winter"]
        )

    with holiday_col:
        holiday = st.selectbox(
            "Holiday",
            ["No Holiday", "Holiday"]
        )

    with functioning_col:
        functioning_day = st.selectbox(
            "Functioning Day",
            ["Yes", "No"]
        )

    st.divider()

    if st.button(
        "🚀 Predict Bike Rentals",
        type="primary",
        use_container_width=True
    ):

        year = selected_date.year
        month = selected_date.month
        day = selected_date.day
        day_of_week = selected_date.weekday()

        if 5 <= hour < 12:
            time_period = "Morning"
        elif 12 <= hour < 17:
            time_period = "Afternoon"
        elif 17 <= hour < 21:
            time_period = "Evening"
        else:
            time_period = "Night"

        input_data = {
            "Hour": hour,
            "Temperature(°C)": temperature,
            "Humidity(%)": humidity,
            "Wind speed (m/s)": wind_speed,
            "Visibility (10m)": visibility,
            "Dew point temperature(°C)": dew_point,
            "Solar Radiation (MJ/m2)": solar_radiation,
            "Rainfall(mm)": rainfall,
            "Snowfall (cm)": snowfall,
            "Seasons": season,
            "Holiday": holiday,
            "Functioning Day": functioning_day,
            "Year": year,
            "Month": month,
            "Day": day,
            "DayOfWeek": day_of_week,
            "Time Period": time_period
        }

        input_df = pd.DataFrame([input_data])

        categorical_columns = [
            "Seasons",
            "Holiday",
            "Functioning Day",
            "Time Period"
        ]

        # Keep all category indicators before reindexing.
        # The saved training columns may use drop_first=True,
        # but this prediction input contains only one row.
        input_df = pd.get_dummies(
            input_df,
            columns=categorical_columns,
            drop_first=False,
            dtype=int
        )

        input_df = input_df.reindex(
            columns=feature_columns,
            fill_value=0
        )

        try:
            input_array = imputer.transform(input_df)

            # Dataset-supported rule: no rentals on non-functioning days.
            if functioning_day == "No":
                prediction = 0
            else:
                raw_prediction = model.predict(input_array)[0]
                prediction = max(0, int(round(raw_prediction)))

            st.session_state["prediction_result"] = {
                "prediction": prediction,
                "input_data": input_data,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")

    # Display the latest prediction.
    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]

        st.divider()
        st.markdown(
            '<div class="section-heading">Prediction Results</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Estimated Bike Rentals",
                f"{result['prediction']:,} bikes"
            )

        with result_col2:
            st.metric(
                "Prediction Hour",
                f"{result['input_data']['Hour']:02d}:00"
            )

        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-label">Predicted rental demand</div>
                <div class="result-value">{result['prediction']:,} bikes</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if result["input_data"]["Functioning Day"] == "No":
            st.info(
                "The selected day is non-functioning. "
                "The system applies the dataset-supported rule and "
                "sets predicted rentals to zero."
            )
        else:
            st.markdown(
    f"""
    <div style="
        background-color: #EAF2E2;
        color: #000000;
        padding: 12px 16px;
        border-radius: 8px;
        font-weight: 600;
    ">
        Estimated demand: {result['prediction']:,} bike rentals.
    </div>
    """,
    unsafe_allow_html=True
)

        st.caption(
            "This is a machine learning estimate, not a guaranteed "
            "real-world rental count."
        )

        st.subheader("📄 Download Prediction Report")

        try:
            pdf_data = generate_prediction_pdf(
                result,
                model,
                feature_columns
            )

            st.download_button(
                label="⬇️ Download Prediction Report (PDF)",
                data=pdf_data,
                file_name="Bike_Demand_Prediction_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as error:
            st.error(f"Could not generate the PDF report: {error}")


# =====================================================
# PAGE 2: ABOUT THE MODEL
# =====================================================

elif page == "About the Model":

    st.markdown(
        '<div class="section-heading">About the Model</div>',
        unsafe_allow_html=True
    )
    st.write(
        "This application uses supervised machine learning to estimate "
        "hourly bike rental demand from environmental, seasonal and "
        "time-related information."
    )

    st.subheader("🤖 Model Information")

    info_col1, info_col2 = st.columns(2)

    with info_col1:
        st.markdown("**Algorithm**")
        st.write("Random Forest Regressor")

        st.markdown("**Learning Type**")
        st.write("Supervised Machine Learning")

        st.markdown("**Prediction Task**")
        st.write("Regression – Bike Rental Count")

    with info_col2:
        st.markdown("**Training Records**")
        st.write("7,008")

        st.markdown("**Testing Records**")
        st.write("1,752")

        st.markdown("**Encoded Model Features**")
        st.write(f"{len(feature_columns)}")

    st.divider()
    st.subheader("📊 Model Evaluation")
    st.caption("Performance on the held-out chronological test dataset.")

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Test R² Score", f"{MODEL_METRICS['R2']:.4f}")
    metric_col2.metric("Test MAE", f"{MODEL_METRICS['MAE']:.2f}")
    metric_col3.metric("Test RMSE", f"{MODEL_METRICS['RMSE']:.2f}")

    with st.expander("Understanding the evaluation metrics"):
        st.markdown(
            """
            - **R² Score:** Measures the proportion of variation in bike
              rental demand explained by the model. The test score of
              0.7498 indicates that approximately 75% of the observed
              variation is explained.
            - **Mean Absolute Error (MAE):** Measures the average absolute
              difference between actual and predicted rental counts.
              The test MAE is approximately 203 bikes.
            - **Root Mean Squared Error (RMSE):** Measures prediction error
              while penalizing larger errors more heavily. The test RMSE
              is approximately 307 bikes.
            """
        )

    st.divider()
    st.subheader("⚙️ Model Development")

    st.markdown(
        """
        The model was developed through the following stages:

        1. Data collection and preprocessing.
        2. Exploratory Data Analysis (EDA).
        3. Feature engineering and categorical encoding.
        4. Chronological training and testing split.
        5. Comparison of multiple regression algorithms.
        6. Random Forest hyperparameter tuning.
        7. Model evaluation using MAE, RMSE and R².
        8. Integration of the Functioning Day business rule.
        """
    )

    st.divider()
    st.subheader("🌿 Important Features")

    st.write(
        "The table below shows the relative importance of every encoded "
        "input feature used by the Random Forest model, ordered from "
        "highest to lowest importance."
    )

    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance (%)": model.feature_importances_ * 100
        }).sort_values(
            by="Importance (%)",
            ascending=False
        ).reset_index(drop=True)

        importance_df["Importance (%)"] = (
            importance_df["Importance (%)"].round(2)
        )

        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True,
            height=min(600, 38 * (len(importance_df) + 1) + 5),
            column_config={
                "Feature": st.column_config.TextColumn("Feature"),
                "Importance (%)": st.column_config.NumberColumn(
                    "Importance (%)",
                    format="%.2f%%"
                )
            }
        )

        st.caption(
            "Feature importance represents the model's global, "
            "split-based importance calculation. It does not establish "
            "causation or explain an individual prediction."
        )
    else:
        st.info("Feature importance is not available for this model.")

    st.markdown(
        """
        <div class="important-note">
            <strong>Important Note</strong>
            <p>
                The reported metrics describe performance on the held-out
                test dataset. Predictions are estimates and may differ
                from actual rental demand. The model's performance is not
                a guarantee of future results.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#C5CEC5;
        padding:18px 10px;
        font-size:13px;
    ">
        <span style="color:#B8DB79;font-weight:800;">
            🚲 BIKE SHARING DEMAND PREDICTION
        </span>
        <br>
        Machine Learning Project | Random Forest Regression
    </div>
    """,
    unsafe_allow_html=True
)
