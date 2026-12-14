
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
from pathlib import Path
from services.risk_engine import assess_risk

st.set_page_config(
    page_title="AutoPart Intelligence",
    page_icon="🏭",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

@st.cache_resource
def load_models():
    return (
        joblib.load(ROOT / "models/machine_failure_model.pkl"),
        joblib.load(ROOT / "models/disruption_model.pkl")
    )

machine_model, disruption_model = load_models()

@st.cache_data
def load_data():
    return pd.read_csv(
        ROOT / "data/processed/automotive_operations.csv"
    )

data = load_data()

st.markdown("""
<style>
[data-testid="stSidebar"] {
    background-color: #142438;
}
[data-testid="stSidebar"] * {
    color: #ffffff;
}
[data-testid="stMetric"] {
    border: 1px solid #64748b;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("🏭 AUTOPART INTELLIGENCE")
st.caption("AI-Enabled Production Disruption Early Warning System")

st.sidebar.title("AUTOPART AI")

page = st.sidebar.radio("Navigation", [
    "Executive Dashboard",
    "Machine Monitoring",
    "Disruption Prediction",
    "Material and Inventory",
    "Quality Monitoring",
    "Workforce and Production",
    "Recommendations",
    "Reports and Analytics"
])

mode = st.sidebar.radio("Operating Mode", [
    "Live Simulation",
    "Dataset Mode"
])

st.sidebar.caption("Simulated automotive manufacturing environment")

if mode == "Dataset Mode":
    uploaded = st.sidebar.file_uploader(
        "Upload automotive CSV", type="csv"
    )

    if uploaded is not None:
        try:
            new_data = pd.read_csv(uploaded)
            missing = set(data.columns) - set(new_data.columns)

            if missing:
                st.error("Missing columns: " + ", ".join(sorted(missing)))
                st.stop()

            numeric = data.select_dtypes(include="number").columns

            for col in numeric:
                new_data[col] = pd.to_numeric(
                    new_data[col], errors="raise"
                )

            if new_data.empty or new_data.isnull().any().any():
                st.error("Dataset is empty or contains missing values.")
                st.stop()

            if not np.isfinite(new_data[numeric].to_numpy()).all():
                st.error("Invalid numeric values.")
                st.stop()

            if (new_data["target_output"] <= 0).any():
                st.error("Target output must be positive.")
                st.stop()

            for col in ["stock_percentage",
                        "workforce_percentage", "defect_rate"]:
                if not new_data[col].between(0, 100).all():
                    st.error(f"Invalid percentage: {col}")
                    st.stop()

            data = new_data

        except Exception as e:
            st.error(f"Invalid dataset: {e}")
            st.stop()

machine = st.sidebar.selectbox(
    "Select Machine", sorted(data["machine_id"].unique())
)

row = data[data["machine_id"] == machine].iloc[-1].copy()

if mode == "Live Simulation":

    scenario = st.sidebar.selectbox("Simulation Scenario", [
        "Normal Operations",
        "Machine Failure",
        "Material Shortage",
        "Workforce Shortage",
        "Quality Issue",
        "Multiple Disruptions"
    ])

    scenarios = {
        "Normal Operations": [45, 3, 50, 90, 95, 2, 20],
        "Machine Failure": [90, 11, 240, 90, 95, 2, 85],
        "Material Shortage": [45, 3, 50, 15, 95, 2, 20],
        "Workforce Shortage": [45, 3, 50, 90, 40, 2, 20],
        "Quality Issue": [45, 3, 50, 90, 95, 12, 20],
        "Multiple Disruptions": [90, 11, 240, 15, 40, 12, 85]
    }

    d = scenarios[scenario]

    fields = [
        ("temperature", "Temperature °C", 20, 110),
        ("vibration", "Vibration mm/s", 0, 15),
        ("tool_wear", "Tool Wear (min)", 0, 300),
        ("stock_percentage", "Material Stock %", 0, 100),
        ("workforce_percentage", "Workforce %", 0, 100),
        ("defect_rate", "Defect Rate %", 0, 20),
        ("last_maintenance_days", "Days Since Maintenance", 0, 120)
    ]

    for i, (field, label, low, high) in enumerate(fields):
        row[field] = st.sidebar.slider(
            label, low, high, d[i],
            key=scenario + field
        )

    row["rotational_speed"] = st.sidebar.slider(
        "Rotational Speed (RPM)", 1100, 2900, 1500
    )

    row["torque"] = st.sidebar.slider(
        "Torque (Nm)", 10, 80, 40
    )

    row["supplier_delay_days"] = st.sidebar.slider(
        "Supplier Delay (days)", 0, 10, 0
    )

    row["target_output"] = 1000

    estimated = int(
        1000 * min(
            row["stock_percentage"],
            row["workforce_percentage"]
        ) / 100 * (1 - row["defect_rate"] / 100)
    )

    row["actual_output"] = st.sidebar.slider(
        "Actual Production Output", 0, 1000,
        estimated, key=scenario + "output"
    )

    row["available_stock"] = int(
        row["required_stock"] * row["stock_percentage"] / 100
    )

    row["workers_available"] = int(
        row["workers_required"] * row["workforce_percentage"] / 100
    )

    row["defect_count"] = round(
        row["inspected_count"] * row["defect_rate"] / 100
    )

    row["production_delay_minutes"] = round(
        480 * (1 - row["actual_output"] / 1000)
    )

# Separate benchmark model inputs
st.sidebar.subheader("AI4I Benchmark Inputs")

air = st.sidebar.slider(
    "Air Temperature (K)", 295.0, 305.0, 300.0
)

process = st.sidebar.slider(
    "Process Temperature (K)", 305.0, 315.0, 310.0
)

product = st.sidebar.selectbox(
    "Product Type", ["L", "M", "H"]
)

machine_input = pd.DataFrame([[
    air, process,
    row["rotational_speed"],
    row["torque"],
    row["tool_wear"],
    {"L": 0, "M": 1, "H": 2}[product]
]], columns=machine_model.feature_names_in_)

op_input = pd.DataFrame([row])[
    disruption_model.feature_names_in_
]

mp = float(machine_model.predict_proba(machine_input)[0][1])
dp = float(disruption_model.predict_proba(op_input)[0][1])

score, level, risks, alerts, units = assess_risk(row, mp, dp)

loss_per_unit = st.sidebar.number_input(
    "Assumed Loss per Unit (₹)", 1, 10000, 150
)

loss = units * loss_per_unit

risk_df = pd.DataFrame({
    "Risk": list(risks.keys()),
    "Score": list(risks.values())
}).sort_values("Score", ascending=False)

alert_df = pd.DataFrame(alerts)

if level == "HIGH":
    st.error(f"{machine}: HIGH DISRUPTION RISK")
elif level == "MEDIUM":
    st.warning(f"{machine}: MEDIUM DISRUPTION RISK")
else:
    st.success(f"{machine}: LOW DISRUPTION RISK")

if page == "Executive Dashboard":

    st.header("Executive Dashboard")

    a, b, c, d = st.columns(4)

    a.metric("Production Lines",
             data["production_line_id"].nunique())
    b.metric("Total Machines",
             data["machine_id"].nunique())
    c.metric("Selected Machine Risk", f"{score:.1f}/100")
    d.metric("Active Risk Factors", len(alerts))

    a, b, c, d = st.columns(4)

    a.metric("Production Efficiency",
             f"{row['actual_output']/row['target_output']*100:.1f}%")
    b.metric("Risk Level", level)
    c.metric("Output Shortfall", int(units))
    d.metric("Estimated Impact", f"₹{loss:,.0f}")

    left, right = st.columns(2)

    with left:
        st.plotly_chart(px.bar(
            risk_df, x="Risk", y="Score",
            color="Score",
            color_continuous_scale=["green", "orange", "red"],
            range_y=[0, 100],
            title="Risk Prioritization"
        ), width="stretch")

    with right:
        production = pd.DataFrame({
            "Category": ["Target", "Actual"],
            "Units": [row["target_output"], row["actual_output"]]
        })

        st.plotly_chart(px.bar(
            production, x="Category", y="Units",
            color="Category",
            title="Target vs Actual Production"
        ), width="stretch")

elif page == "Machine Monitoring":

    st.header("Machine Monitoring")

    a, b, c, d = st.columns(4)

    a.metric("Temperature", f"{row['temperature']:.1f} °C")
    b.metric("Vibration", f"{row['vibration']:.1f} mm/s")
    c.metric("Tool Wear", f"{row['tool_wear']} min")
    d.metric("Benchmark Failure Probability", f"{mp*100:.1f}%")

    st.dataframe(pd.DataFrame([row])[[
        "machine_id", "machine_type", "rotational_speed",
        "torque", "last_maintenance_days"
    ]], hide_index=True)

    history = data[data["machine_id"] == machine].sort_values("timestamp")

    st.plotly_chart(px.line(
        history.tail(50), x="timestamp", y="temperature",
        title="Historical Synthetic Temperature Readings"
    ), width="stretch")

elif page == "Disruption Prediction":

    st.header("AI Disruption Prediction")

    a, b, c = st.columns(3)

    a.metric("AI4I Failure Probability", f"{mp*100:.1f}%")
    b.metric("Operational Model Probability", f"{dp*100:.1f}%")
    c.metric("Combined Risk Score", f"{score:.1f}/100")

    st.progress(int(score))

    st.subheader("Possible Contributing Factors")

    if alerts:
        for alert in alerts:
            st.write(
                f"**{alert['Risk']}** — "
                f"Risk indicator: {alert['Score']}/100"
            )
    else:
        st.success("No rule-based warning factors detected.")

    importance = pd.DataFrame({
        "Feature": machine_model.feature_names_in_,
        "Importance": machine_model.feature_importances_
    })

    st.plotly_chart(px.bar(
        importance, x="Importance", y="Feature",
        orientation="h", title="Global Model Feature Importance"
    ), width="stretch")

    st.caption("Feature importance is global, not proof of an individual root cause.")

elif page == "Material and Inventory":

    st.header("Material and Inventory")

    a, b, c = st.columns(3)

    a.metric("Available Stock", int(row["available_stock"]))
    b.metric("Required Stock", int(row["required_stock"]))
    c.metric("Stock Availability", f"{row['stock_percentage']:.1f}%")

    st.progress(int(row["stock_percentage"]))

    if row["stock_percentage"] < 30:
        st.error("Critical material shortage. Replenishment required.")

    st.write("Supplier delay:", row["supplier_delay_days"], "days")

    st.dataframe(data[[
        "component_type", "material_name",
        "available_stock", "required_stock",
        "supplier_delay_days"
    ]].tail(30), hide_index=True)

elif page == "Quality Monitoring":

    st.header("Quality Monitoring")

    a, b, c = st.columns(3)

    a.metric("Inspected", int(row["inspected_count"]))
    b.metric("Defective", int(row["defect_count"]))
    c.metric("Defect Rate", f"{row['defect_rate']:.1f}%")

    if row["defect_rate"] > 6:
        st.error("Quality deviation detected.")

    st.plotly_chart(px.box(
        data, x="component_type", y="defect_rate",
        color="component_type",
        title="Synthetic Component Quality Analysis"
    ), width="stretch")

elif page == "Workforce and Production":

    st.header("Workforce and Production")

    a, b, c, d = st.columns(4)

    a.metric("Workers Required", int(row["workers_required"]))
    b.metric("Workers Available", int(row["workers_available"]))
    c.metric("Workforce", f"{row['workforce_percentage']:.1f}%")
    d.metric("Delay Indicator", f"{row['production_delay_minutes']:.0f} min")

    st.plotly_chart(px.bar(
        data.groupby("shift_type")[
            ["workers_required", "workers_available"]
        ].sum().reset_index(),
        x="shift_type",
        y=["workers_required", "workers_available"],
        barmode="group",
        title="Historical Shift Workforce Analysis"
    ), width="stretch")

elif page == "Recommendations":

    st.header("AI Recommendations and Alert Management")

    if alerts:
        st.dataframe(alert_df, hide_index=True)

        if "workflow" not in st.session_state:
            st.session_state.workflow = {}

        for alert in alerts:
            alert_id = machine + "-" + alert["Risk"]

            with st.expander(alert_id):

                st.write("Severity:", alert["Severity"])
                st.write("Action:", alert["Action"])
                st.write("Department:", alert["Department"])

                status = st.selectbox(
                    "Alert Status",
                    ["New", "Acknowledged", "In Progress", "Resolved"],
                    key=alert_id
                )

                st.session_state.workflow[alert_id] = status

        st.caption("Workflow changes are local to this session. No external notifications are sent.")

    else:
        st.success("No active rule-based alerts.")

else:

    st.header("Reports and Analytics")

    with open(ROOT / "models/metrics.json") as f:
        metrics = json.load(f)

    for name, result in metrics.items():

        st.subheader(name)

        cols = st.columns(5)

        for col, key in zip(cols, [
            "Accuracy", "Precision", "Recall",
            "F1 Score", "ROC AUC"
        ]):
            col.metric(key, f"{result[key]*100:.2f}%")

        st.write("Average Precision:", result["Average Precision"])

        st.plotly_chart(px.imshow(
            result["Confusion Matrix"],
            text_auto=True,
            x=["Normal", "Disruption"],
            y=["Normal", "Disruption"],
            labels={"x": "Predicted", "y": "Actual"},
            title=name + " Confusion Matrix"
        ), width="stretch")

    st.download_button(
        "Download Risk Report",
        risk_df.to_csv(index=False),
        "risk_report.csv",
        "text/csv"
    )

    st.download_button(
        "Download Automotive Dataset",
        data.to_csv(index=False),
        "automotive_operations.csv",
        "text/csv"
    )

    st.markdown(
        "[Official UCI AI4I Dataset — CC BY 4.0]"
        "(https://archive.ics.uci.edu/dataset/601/ai4i)"
    )

st.divider()

st.caption(
    "AUTOPART INTELLIGENCE | Predict • Prioritize • Prevent"
)

st.caption(
    "Hackathon prototype. AI4I is a synthetic benchmark. "
    "Automotive data and live scenarios are simulated. "
    "Risk scores are heuristic, not calibrated probabilities. "
    "Financial impact uses an assumed loss per unit. "
    "Future failure timing is not validated."
)
