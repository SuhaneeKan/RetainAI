import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt
from components.cards import render_driver_card
from services.recommendation_service import generate_ai_recommendations
from utils.constants import FEATURE_INFO as FEATURE_DETAILS 
from faker import Faker

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="RetainAI",
    page_icon="🧠",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main{
    background:#f8fafc;
}

h1{
    color:#1e3a8a;
}

div[data-testid="metric-container"]{
    background:white;
    border-radius:15px;
    padding:18px;
    box-shadow:0px 3px 15px rgba(0,0,0,.08);
}

section[data-testid="stSidebar"]{
    background:#0f172a;
}

section[data-testid="stSidebar"] *{
    color:white;
}

</style>
""",unsafe_allow_html=True)

# ==========================================
# LOAD DATA
# ==========================================
@st.cache_data
def load_data():

    df = pd.read_csv("employees_master.csv")

    return df


df = load_data()


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load("attrition_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")
X_train = joblib.load("X_train.pkl")
# ==========================
# SHAP EXPLAINER
# ==========================

explainer = shap.TreeExplainer(model)

FEATURE_DETAILS = {

    "OverTime": {
        "icon": "🔥",
        "title": "Overtime",
        "category": "Primary Risk Driver"
    },

    "MonthlyIncome": {
        "icon": "💰",
        "title": "Compensation",
        "category": "Financial"
    },

    "JobSatisfaction": {
        "icon": "😊",
        "title": "Job Satisfaction",
        "category": "Employee Experience"
    },

    "WorkLifeBalance": {
        "icon": "🏡",
        "title": "Work-Life Balance",
        "category": "Employee Wellbeing"
    },

    "EnvironmentSatisfaction": {
        "icon": "🏢",
        "title": "Work Environment",
        "category": "Culture"
    },

    "RelationshipSatisfaction": {
        "icon": "🤝",
        "title": "Manager Relationship",
        "category": "Leadership"
    },

    "StockOptionLevel": {
        "icon": "📈",
        "title": "Stock Benefits",
        "category": "Retention Benefits"
    },

    "DistanceFromHome": {
        "icon": "🚗",
        "title": "Commute",
        "category": "Location"
    },

    "YearsAtCompany": {
        "icon": "📅",
        "title": "Tenure",
        "category": "Career Growth"
    }
}

# ==========================================
# EXECUTIVE SUMMARY
# ==========================================

def executive_summary(employee):

    return f"""
The **Random Forest AI model** predicts that **{employee['EmployeeName']}**
has a **high likelihood of attrition**.

The primary factors contributing to this prediction are:

{employee['AI Risk Drivers']}

Based on these AI-identified drivers, the system recommends
targeted HR interventions to improve employee retention.
"""


# ==========================================
# DRIVER BADGES
# ==========================================

DRIVER_BADGES = {
    "OverTime": "🔥 Overtime",
    "MonthlyIncome": "💰 Compensation",
    "JobSatisfaction": "😊 Job Satisfaction",
    "WorkLifeBalance": "🏡 Work-Life Balance",
    "EnvironmentSatisfaction": "🏢 Work Environment",
    "RelationshipSatisfaction": "🤝 Manager Relationship",
    "YearsAtCompany": "📈 Career Growth",
    "DistanceFromHome": "🚗 Commute Distance",
    "StockOptionLevel": "📊 Stock Benefits",
    "JobLevel": "🎯 Job Level",
    "Age": "👤 Age",
    "Department": "🏢 Department",
    "JobRole": "💼 Job Role"
}


# ==========================================
# AI HR COPILOT CARD
# ==========================================

def display_employee_card(employee):

    st.markdown("---")

    col1, col2 = st.columns([3, 1])

    with col1:

        st.subheader(f"👤 {employee['EmployeeName']}")

        st.caption(
            f"🆔 {employee['EmployeeID']} | "
            f"{employee['Department']} | "
            f"{employee['JobRole']}"
        )

    with col2:

        st.metric(
            "Retention Score",
            f"{employee['RetentionScore']}%"
        )

        score = employee["RetentionScore"]

        if score < 40:
            st.error("🔴 HIGH RISK")

        elif score < 70:
            st.warning("🟡 MEDIUM RISK")

        else:
            st.success("🟢 LOW RISK")

    with st.expander("🤖 AI HR Copilot", expanded=True):

        # -----------------------------------
        # AI Analysis
        # -----------------------------------

        st.markdown("### 🧠 AI Analysis")

        st.info(employee["AI Summary"])

        # -----------------------------------
        # Top Drivers
        # -----------------------------------

        st.markdown("### 🔥 Top Risk Drivers")

        drivers = employee["AI Risk Drivers"].split(",")
        drivers = list(dict.fromkeys(driver.strip() for driver in drivers))

        cols = st.columns(len(drivers))

        for col, driver in zip(cols, drivers):

            driver = driver.strip()

            badge = DRIVER_BADGES.get(
                driver,
                f"📌 {driver}"
            )

            with col:
                render_driver_card(driver)

        # -----------------------------------
        # Recommendations
        # -----------------------------------

        st.markdown("### 💡 AI Recommendations")

        recommendations = employee["Recommendation"].split("\n")

        for rec in recommendations:

            if rec.strip():

                st.success(rec)

        # -----------------------------------
        # Executive Summary
        # -----------------------------------

        st.markdown("### 📋 Executive Summary")

        st.write(
            executive_summary(employee)
        )

        # -----------------------------------
        # Expected Impact
        # -----------------------------------

        st.markdown("### 📈 Expected HR Impact")

        if score < 40:

            st.progress(0.90)

            st.error(
                "Very High Priority • Immediate HR Action Recommended"
            )

        elif score < 70:

            st.progress(0.60)

            st.warning(
                "Moderate Priority • Monitor and Engage Employee"
            )

        else:

            st.progress(0.25)

            st.success(
                "Low Priority • Continue Regular Monitoring"
            )

# ==========================================
# DEFAULT VALUES
# ==========================================

defaults={}

for col in df.columns:

    if col=="Attrition":
        continue

    if df[col].dtype=="object":
        defaults[col]=df[col].mode()[0]

    else:
        defaults[col]=df[col].median()

# ==========================================
# TITLE
# ==========================================

st.title("🧠 RetainAI")

st.caption("AI-Powered Employee Attrition Prediction & HR Decision Support System")

# ==========================================
# SIDEBAR
# ==========================================

page = st.sidebar.radio(
    "Navigation",
    [
        "📊 Dashboard",
        "🤖 Predict Employee",
        "👥 Employee Risk Center",
        "🏆 Employee Rankings",
        "📈 Model Performance",
        "👥 Employee Comparison",
        "💡 Recommendations",
        "📈 What-If Analysis",
        "🧠 Explain AI",
        "ℹ About"
    ]
)

# ==========================================
# DASHBOARD
# ==========================================

if page=="📊 Dashboard":

    st.header("HR Dashboard")
    st.success(
    "AI Workforce Health: All employee risk scores, recommendations, and retention insights shown in this dashboard are generated using the trained Random Forest Machine Learning model."
)

    c1,c2,c3,c4=st.columns(4)

    c1.metric(
        "Employees",
        len(df)
    )

    attrition_rate=round(
        (df["Attrition"]=="Yes").mean()*100,
        2
    )

    c2.metric(
        "Attrition Rate",
        f"{attrition_rate}%"
    )

    c3.metric(
        "Retention Rate",
        f"{100-attrition_rate}%"
    )

    c4.metric(
        "Average Age",
        round(df["Age"].mean(),1)
    )

    st.divider()

    left,right=st.columns(2)

    with left:

        dept=df["Department"].value_counts().reset_index()

        dept.columns=["Department","Employees"]

        fig=px.bar(
            dept,
            x="Department",
            y="Employees",
            color="Department",
            text="Employees",
            title="Department Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig2=px.pie(
            df,
            names="Attrition",
            title="Employee Attrition"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )



# ==========================================
# PLACEHOLDERS
# ==========================================

elif page=="🤖 Predict Employee":

    st.header("🤖 Employee Attrition Prediction")

    st.write("Enter employee details to predict attrition risk.")

    col1,col2=st.columns(2)

    with col1:

        age=st.slider("Age",18,60,30)

        income=st.slider(
            "Monthly Income",
            1000,
            25000,
            5000,
            step=500
        )

        overtime=st.selectbox(
            "OverTime",
            ["No","Yes"]
        )

        department=st.selectbox(
            "Department",
            sorted(df["Department"].unique())
        )

    with col2:

        satisfaction=st.slider(
            "Job Satisfaction",
            1,
            4,
            3
        )

        worklife=st.slider(
            "Work Life Balance",
            1,
            4,
            3
        )

        years=st.slider(
            "Years At Company",
            0,
            40,
            5
        )

        gender=st.selectbox(
            "Gender",
            sorted(df["Gender"].unique())
        )

    if st.button("Predict Employee Risk"):

        employee=defaults.copy()

        employee["Age"]=age
        employee["MonthlyIncome"]=income
        employee["OverTime"]=overtime
        employee["Department"]=department
        employee["JobSatisfaction"]=satisfaction
        employee["WorkLifeBalance"]=worklife
        employee["YearsAtCompany"]=years
        employee["Gender"]=gender
        # Save employee for SHAP explanation
        st.session_state["employee"] = employee
        st.session_state["employee"] = employee

        input_df=pd.DataFrame([employee])

        # Encode categorical columns
        for col,le in label_encoders.items():

            if col in input_df.columns:

                input_df[col]=le.transform(input_df[col])

        # Match training columns
        input_df=input_df[model.feature_names_in_]

        prediction=model.predict(input_df)[0]

        probability=model.predict_proba(input_df)[0][1]

        probability=round(probability*100,2)
        st.session_state["employee"] = employee
        st.session_state["probability"] = probability
        

        st.divider()

        c1,c2=st.columns([2,1])

        with c1:

            st.metric(
                "Probability of Attrition",
                f"{probability}%"
            )

            st.progress(probability/100)

        with c2:

            if prediction==1:

                st.error("🔴 HIGH ATTRITION RISK")

            else:

                st.success("🟢 LOW ATTRITION RISK")

        st.subheader("💡 HR Recommendations")

        if overtime=="Yes":
            st.write("✅ Reduce overtime workload")

        if satisfaction<=2:
            st.write("✅ Improve employee engagement")

        if worklife<=2:
            st.write("✅ Improve work-life balance")

        if income<4000:
            st.write("✅ Review compensation")

        if years<3:
            st.write("✅ Provide mentoring & onboarding support")
            # ==========================================
# EMPLOYEE RISK CENTER
# ==========================================

elif page == "👥 Employee Risk Center":

    st.header("Employee Risk Center")

    st.write(
        "Search an employee using Employee ID, Name or Email."
    )

    # ==========================================
# SEARCHABLE EMPLOYEE DROPDOWN
# ==========================================

    df["Search"] = (
        df["EmployeeID"].astype(str)
        + " | "
        + df["EmployeeName"]
        + " | "
        + df["Email"]
    )

    selected_employee = st.selectbox(
        "Search Employee",
        options=df["Search"].tolist(),
        index=None,
        placeholder="Search by Name, Employee ID or Email..."
    )

    if selected_employee:

        emp_id = selected_employee.split("|")[0].strip()

        results = df[
            df["EmployeeID"] == emp_id
        ]


        if len(results) == 0:

            st.error("No employee found.")

        else:

            employee = results.iloc[0]

            st.divider()

            st.subheader("Employee Profile")

            col1, col2 = st.columns(2)

            with col1:

                st.write(f"**Employee Name:** {employee['EmployeeName']}")
                st.write(f"**Employee ID:** {employee['EmployeeID']}")
                st.write(f"**Department:** {employee['Department']}")
                st.write(f"**Job Role:** {employee['JobRole']}")

            with col2:

                st.write(f"**Email:** {employee['Email']}")
                st.write(f"**Age:** {employee['Age']}")
                st.write(f"**Monthly Income:** ₹{employee['MonthlyIncome']}")
                st.write(f"**Years at Company:** {employee['YearsAtCompany']}")
            # ==========================================
            # AI RISK ASSESSMENT
            # ==========================================

            employee_df = pd.DataFrame([employee])

            employee_df = employee_df.drop(
                [
                    "EmployeeID",
                    "EmployeeName",
                    "Email",
                    "Attrition"
                ],
                axis=1
            )

            for col, le in label_encoders.items():

                if col in employee_df.columns:

                    employee_df[col] = le.transform(
                        employee_df[col].astype(str)
                    )

            employee_df = employee_df[model.feature_names_in_]

            probability = model.predict_proba(employee_df)[0][1]

            retention_score = round((1 - probability) * 100, 1)

            st.divider()

            st.subheader("Employee Risk Assessment")

            left, right = st.columns(2)

            with left:

                st.metric(
                    "Retention Score",
                    f"{retention_score}/100"
                )

            with right:

                if retention_score >= 70:

                    st.success("Low Attrition Risk")

                elif retention_score >= 40:

                    st.warning("Medium Attrition Risk")

                else:

                    st.error("High Attrition Risk")
# ==========================================
# EMPLOYEE RANKINGS
# ==========================================

elif page == "🏆 Employee Rankings":

    st.header("Employee Rankings")

    st.write(
        "Employees ranked based on Retention Score. Lower scores indicate higher attrition risk."
    )

    # Make a copy
    ranking_df = df.copy()

    # Data for prediction
    prediction_df = ranking_df.drop(
        [
            "EmployeeID",
            "EmployeeName",
            "Email",
            "Attrition"
        ],
        axis=1
    )

    # Encode categorical columns
    for col, le in label_encoders.items():

        if col in prediction_df.columns:

            prediction_df[col] = le.transform(
                prediction_df[col].astype(str)
            )

    # Match model training order
    prediction_df = prediction_df[model.feature_names_in_]

    # Predict probability
    probabilities = model.predict_proba(prediction_df)[:, 1]

    # Convert to Retention Score
    ranking_df["RetentionScore"] = (
        (1 - probabilities) * 100
    ).round(1)

    # Risk Category
    def risk(score):

        if score >= 70:
            return "Low"

        elif score >= 40:
            return "Medium"

        else:
            return "High"

    ranking_df["Risk"] = ranking_df["RetentionScore"].apply(risk)

    # Recommendation
    def recommendation(score):

        if score >= 70:
            return "Continue Monitoring"

        elif score >= 40:
            return "Employee Engagement"

        else:
            return "Immediate HR Intervention"

    ranking_df["Recommendation"] = ranking_df["RetentionScore"].apply(
        recommendation
    )

    # Sort employees
    ranking_df = ranking_df.sort_values(
        by="RetentionScore",
        ascending=True
    )

    st.subheader("Employee Rankings")

    high_count = len(
        ranking_df[ranking_df["Risk"] == "High"]
    )

    medium_count = len(
        ranking_df[ranking_df["Risk"] == "Medium"]
    )

    low_count = len(
        ranking_df[ranking_df["Risk"] == "Low"]
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "High Risk Employees",
            high_count
        )

    with c2:

        st.metric(
            "Medium Risk Employees",
            medium_count
        )

    with c3:

        st.metric(
            "Low Risk Employees",
            low_count
        )

    st.divider()

    high_tab, medium_tab, low_tab = st.tabs(
        [
            "🔴 High Risk",
            "🟡 Medium Risk",
            "🟢 Low Risk"
        ]
    )

    columns = [
        "EmployeeID",
        "EmployeeName",
        "Department",
        "JobRole",
        "RetentionScore",
        "Risk",
        "Recommendation"
    ]

    with high_tab:

        st.write("### Employees Requiring Immediate Attention")

        high_df = ranking_df[
            ranking_df["Risk"] == "High"
        ][columns]

        st.dataframe(
            high_df,
            use_container_width=True,
            hide_index=True
        )

    with medium_tab:

        st.write("### Employees to Monitor")

        medium_df = ranking_df[
            ranking_df["Risk"] == "Medium"
        ][columns]

        st.dataframe(
            medium_df,
            use_container_width=True,
            hide_index=True
        )

    with low_tab:

        st.write("### Stable Employees")

        low_df = ranking_df[
            ranking_df["Risk"] == "Low"
        ][columns]

        st.dataframe(
            low_df,
            use_container_width=True,
            hide_index=True
        )

# ==========================================# ==========================================# ==========================================# ==========================================
# EMPLOYEE COMPARISON
# ==========================================

elif page == "👥 Employee Comparison":

    st.header("👥 Employee Comparison")

    st.write(
        "Compare employees based on AI-generated Retention Score and HR attributes."
    )

    # =====================================================
    # FILTERS
    # =====================================================

    col1, col2 = st.columns(2)

    with col1:

        department = st.selectbox(
            "🏢 Department",
            ["All"] + sorted(df["Department"].unique())
        )

    with col2:

        temp_df = df.copy()

        if department != "All":
            temp_df = temp_df[
                temp_df["Department"] == department
            ]

        job_role = st.selectbox(
            "💼 Job Role",
            ["All"] + sorted(temp_df["JobRole"].unique())
        )

    # =====================================================
    # FILTER DATA
    # =====================================================

    display_df = df.copy()

    if department != "All":
        display_df = display_df[
            display_df["Department"] == department
        ]

    if job_role != "All":
        display_df = display_df[
            display_df["JobRole"] == job_role
        ]

    # =====================================================
    # MODEL PREDICTION
    # =====================================================

    prediction_df = display_df.drop(
        [
            "EmployeeID",
            "EmployeeName",
            "Email",
            "Attrition"
        ],
        axis=1
    )

    for col, le in label_encoders.items():

        if col in prediction_df.columns:

            prediction_df[col] = le.transform(
                prediction_df[col].astype(str)
            )

    prediction_df = prediction_df[
        model.feature_names_in_
    ]

    probabilities = model.predict_proba(
        prediction_df
    )[:, 1]

    display_df["RetentionScore"] = (
        (1 - probabilities) * 100
    ).round(1)

    # =====================================================
    # RISK CATEGORY
    # =====================================================

    def risk(score):

        if score >= 70:
            return "Low"
        elif score >= 40:
            return "Medium"
        else:
            return "High"

    display_df["Risk"] = display_df["RetentionScore"].apply(risk)

    risk_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    display_df["RiskOrder"] = display_df["Risk"].map(risk_order)

    display_df = display_df.sort_values(
        ["RiskOrder", "RetentionScore"]
    )

    # =====================================================
    # KPI CARDS
    # =====================================================

    high_count = len(
        display_df[
            display_df["Risk"] == "High"
        ]
    )

    medium_count = len(
        display_df[
            display_df["Risk"] == "Medium"
        ]
    )

    low_count = len(
        display_df[
            display_df["Risk"] == "Low"
        ]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Visible Employees",
        len(display_df)
    )

    c2.metric(
        "🔴 High Risk",
        high_count
    )

    c3.metric(
        "🟡 Medium Risk",
        medium_count
    )

    c4.metric(
        "🟢 Low Risk",
        low_count
    )

    st.divider()

    # =====================================================
    # DISPLAY COLUMN
    # =====================================================

    display_df["Display"] = (
        display_df["EmployeeID"].astype(str)
        + " | "
        + display_df["EmployeeName"]
        + " | "
        + display_df["Department"]
        + " | "
        + display_df["JobRole"]
        + " | "
        + display_df["Risk"]
        + " Risk | Score: "
        + display_df["RetentionScore"].astype(str)
    )

    # =====================================================
    # SESSION STATE
    # =====================================================

    if "selected_employees" not in st.session_state:
        st.session_state.selected_employees = []

    visible_employees = display_df["Display"].tolist()

    st.session_state.selected_employees = [
        emp
        for emp in st.session_state.selected_employees
        if emp in visible_employees
    ]

    # =====================================================
    # QUICK SELECT BUTTONS
    # =====================================================

    b1, b2, b3, b4, b5 = st.columns(5)

    with b1:

        if st.button(
            "✅ Select All",
            use_container_width=True
        ):
            st.session_state.selected_employees = visible_employees
            st.rerun()

    with b2:

        if st.button(
            "🔴 High",
            use_container_width=True
        ):
            st.session_state.selected_employees = display_df[
                display_df["Risk"] == "High"
            ]["Display"].tolist()
            st.rerun()

    with b3:

        if st.button(
            "🟡 Medium",
            use_container_width=True
        ):
            st.session_state.selected_employees = display_df[
                display_df["Risk"] == "Medium"
            ]["Display"].tolist()
            st.rerun()

    with b4:

        if st.button(
            "🟢 Low",
            use_container_width=True
        ):
            st.session_state.selected_employees = display_df[
                display_df["Risk"] == "Low"
            ]["Display"].tolist()
            st.rerun()

    with b5:

        if st.button(
            "❌ Clear",
            use_container_width=True
        ):
            st.session_state.selected_employees = []
            st.rerun()

    # =====================================================
    # EMPLOYEE MULTISELECT
    # =====================================================

    selected = st.multiselect(
        "👥 Select Employees for AI Comparison",
        options=visible_employees,
        default=st.session_state.selected_employees,
        key="employee_selector",
        placeholder="Search Employee..."
    )

    st.session_state.selected_employees = selected

    left, right = st.columns(2)

    with left:

        st.metric(
            "Selected Employees",
            len(selected)
        )

    with right:

        if len(selected) == 0:
            st.info("No employees selected.")
        elif len(selected) == 1:
            st.warning("Select at least 2 employees.")
        else:
            st.success(f"{len(selected)} employees selected")

    st.divider()

    # ===== END OF PART 1 =====
    # =====================================================
    # COMPARE BUTTON
    # =====================================================

    compare = st.button(
        "🔍 Compare Selected Employees",
        use_container_width=True
    )

    if compare:

        if len(selected) < 2:

            st.warning(
                "Please select at least two employees."
            )

        else:

            ids = [
                item.split("|")[0].strip()
                for item in selected
            ]

            compare_df = display_df[
                display_df["EmployeeID"].isin(ids)
            ].copy()

            compare_df = compare_df.sort_values(
                ["RiskOrder", "RetentionScore"]
            )

            st.subheader("📊 Comparison Results")

            comparison_columns = [
                "EmployeeName",
                "Department",
                "JobRole",
                "MonthlyIncome",
                "OverTime",
                "JobSatisfaction",
                "WorkLifeBalance",
                "YearsAtCompany",
                "RetentionScore",
                "Risk"
            ]

            st.dataframe(
                compare_df[comparison_columns],
                hide_index=True,
                use_container_width=True
            )

            st.divider()

            # =====================================================
            # EXECUTIVE SUMMARY
            # =====================================================

            highest = compare_df.iloc[-1]
            lowest = compare_df.iloc[0]

            c1, c2 = st.columns(2)

            with c1:

                st.success(
                    f"""
🏆 **Most Stable Employee**

**{highest['EmployeeName']}**

**Department:** {highest['Department']}

**Retention Score:** {highest['RetentionScore']:.1f}/100
"""
                )

            with c2:

                st.error(
                    f"""
🚨 **Highest Risk Employee**

**{lowest['EmployeeName']}**

**Department:** {lowest['Department']}

**Retention Score:** {lowest['RetentionScore']:.1f}/100
"""
                )

            st.divider()

            st.info(
                f"""
### AI Executive Summary

Among the selected employees, **{lowest['EmployeeName']}** currently has the
lowest AI-generated **Retention Score** and should be prioritized for HR intervention.

**Risk Level:** {lowest['Risk']}

**Retention Score:** {lowest['RetentionScore']:.1f}/100

Consider reviewing workload, compensation, work-life balance, and employee engagement for this employee.
"""
            )
 
# ==========================================# ==========================================# ==========================================# ==========================================
# RECOMMENDATION DASHBOARD
elif page == "💡 Recommendations":

    st.title("🤖 AI HR Copilot")

    st.caption(
        "AI-powered employee retention recommendations using Random Forest and SHAP Explainable AI."
    )

    # ==========================================
    # PREPARE DATA
    # ==========================================

    recommendation_df = df.copy()

    prediction_df = recommendation_df.drop(
        [
            "EmployeeID",
            "EmployeeName",
            "Email",
            "Attrition"
        ],
        axis=1
    )

    # Encode categorical variables
    for col, le in label_encoders.items():

        if col in prediction_df.columns:

            prediction_df[col] = le.transform(
                prediction_df[col].astype(str)
            )

    prediction_df = prediction_df[
        model.feature_names_in_
    ]

    probabilities = model.predict_proba(
        prediction_df
    )[:, 1]

    recommendation_df["RetentionScore"] = (
        (1 - probabilities) * 100
    ).round(1)

    # ==========================================
    # RISK CATEGORY
    # ==========================================

    def risk(score):

        if score < 40:
            return "High"

        elif score < 70:
            return "Medium"

        return "Low"

    recommendation_df["Risk"] = recommendation_df[
        "RetentionScore"
    ].apply(risk)

    # ==========================================
    # KPI CARDS
    # ==========================================

    total = len(recommendation_df)

    high = len(
        recommendation_df[
            recommendation_df["Risk"] == "High"
        ]
    )

    medium = len(
        recommendation_df[
            recommendation_df["Risk"] == "Medium"
        ]
    )

    low = len(
        recommendation_df[
            recommendation_df["Risk"] == "Low"
        ]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Employees",
        total
    )

    c2.metric(
        "🔴 High Risk",
        high
    )

    c3.metric(
        "🟡 Medium Risk",
        medium
    )

    c4.metric(
        "🟢 Low Risk",
        low
    )

    st.divider()

    # ==========================================
    # FILTERS
    # ==========================================

    col1, col2 = st.columns(2)

    with col1:

        department_filter = st.selectbox(
            "🏢 Department",
            ["All"] + sorted(recommendation_df["Department"].unique())
        )

    with col2:

        risk_filter = st.selectbox(
            "🚨 Risk Level",
            ["All", "High", "Medium", "Low"]
        )

    # ==========================================
    # APPLY FILTERS
    # ==========================================

    filtered_df = recommendation_df.copy()

    if department_filter != "All":

        filtered_df = filtered_df[
            filtered_df["Department"] == department_filter
        ]

    if risk_filter != "All":

        filtered_df = filtered_df[
            filtered_df["Risk"] == risk_filter
        ]

    st.divider()

    # ==========================================
    # SEARCH EMPLOYEE
    # ==========================================

    filtered_df["Search"] = (
        filtered_df["EmployeeName"]
        + " | "
        + filtered_df["EmployeeID"].astype(str)
        + " | "
        + filtered_df["Department"]
    )

    selected_employee = st.selectbox(
        "🔍 Search Employee",
        filtered_df["Search"].tolist(),
        index=None,
        placeholder="Search employee..."
    )

    if selected_employee is None:

        st.info(
            "👆 Select an employee to view the AI Copilot analysis."
        )

    else:

        employee_id = selected_employee.split("|")[1].strip()

        employee = filtered_df[
            filtered_df["EmployeeID"].astype(str) == employee_id
        ].iloc[0]
        # ==========================================
        # SHAP ANALYSIS
        # ==========================================

        employee_features = employee.drop(
            [
                "EmployeeID",
                "EmployeeName",
                "Email",
                "Attrition",
                "RetentionScore",
                "Risk",
                "Search"
            ],
            errors="ignore"
        )

        employee_features = pd.DataFrame([employee_features])

        for col, le in label_encoders.items():

            if col in employee_features.columns:

                employee_features[col] = le.transform(
                    employee_features[col].astype(str)
                )

        employee_features = employee_features[
            model.feature_names_in_
        ]

        # ==========================================
        # SHAP ANALYSIS
        # ==========================================

        shap_values = explainer.shap_values(employee_features)

        if isinstance(shap_values, list):
            employee_shap = shap_values[1][0]
        else:
            employee_shap = np.array(shap_values)[0, :, 1]

        # ==========================================
        # GENERATE AI RECOMMENDATIONS
        # ==========================================

        drivers, recommendations = generate_ai_recommendations(
            employee,
            employee_shap
        )

        employee = employee.copy()

        employee["AI Risk Drivers"] = ", ".join(
            [d["feature"] for d in drivers]
        )

        employee["Recommendation"] = "\n".join(
            [f"• {r['recommendation']}" for r in recommendations]
        )

        employee["AI Summary"] = (
            f"The Random Forest model predicts a "
            f"{employee['Risk']} attrition risk with a "
            f"Retention Score of {employee['RetentionScore']:.1f}%. "
            f"The strongest factors influencing this prediction are "
            f"{employee['AI Risk Drivers']}."
        )

        # ==========================================
        # TOP SHAP DRIVERS
        # ==========================================

        feature_importance = pd.DataFrame({
            "Feature": employee_features.columns,
            "Impact": np.abs(employee_shap)
        })

        feature_importance = (
            feature_importance
            .sort_values(
                "Impact",
                ascending=False
            )
            .head(3)
        )

        st.divider()

        st.subheader("🧠 Top AI Risk Drivers")

        cols = st.columns(len(feature_importance))

        for col, (_, row) in zip(cols, feature_importance.iterrows()):
            with col:
                render_driver_card(row["Feature"])


        st.divider()

        # ==========================================
        # EMPLOYEE PROFILE
        # ==========================================

        st.subheader("👤 Employee Profile")

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Employee",
                employee["EmployeeName"]
            )

            st.metric(
                "Department",
                employee["Department"]
            )

            st.metric(
                "Job Role",
                employee["JobRole"]
            )

        with c2:

            st.metric(
                "Retention Score",
                f"{employee['RetentionScore']:.1f}%"
            )

            st.metric(
                "Risk Level",
                employee["Risk"]
            )

            st.metric(
                "Monthly Income",
                f"₹{employee['MonthlyIncome']:,}"
            )

        st.divider()

        # ==========================================
        # AI COPILOT CARD
        # ==========================================

        display_employee_card(employee)

        st.divider()

        # ==========================================
        # RAW EMPLOYEE DATA
        # ==========================================

        with st.expander("📋 Employee Details"):

            st.dataframe(
                employee.to_frame().T,
                use_container_width=True
            )
elif page == "📈 What-If Analysis":
    st.header("📈 What-If Analysis")

    st.info("Modify employee attributes and observe how attrition risk changes instantly.")

    col1,col2=st.columns(2)

    with col1:

        age=st.slider("Age",18,60,30,key="w_age")

        income=st.slider(
            "Monthly Income",
            1000,
            25000,
            5000,
            step=500,
            key="w_income"
        )

        overtime=st.selectbox(
            "OverTime",
            ["No","Yes"],
            key="w_ot"
        )

        department=st.selectbox(
            "Department",
            sorted(df["Department"].unique()),
            key="w_dep"
        )

    with col2:

        satisfaction=st.slider(
            "Job Satisfaction",
            1,
            4,
            3,
            key="w_sat"
        )

        worklife=st.slider(
            "Work Life Balance",
            1,
            4,
            3,
            key="w_wlb"
        )

        years=st.slider(
            "Years At Company",
            0,
            40,
            5,
            key="w_years"
        )

        gender=st.selectbox(
            "Gender",
            sorted(df["Gender"].unique()),
            key="w_gender"
        )

    employee=defaults.copy()

    employee["Age"]=age
    employee["MonthlyIncome"]=income
    employee["OverTime"]=overtime
    employee["Department"]=department
    employee["JobSatisfaction"]=satisfaction
    employee["WorkLifeBalance"]=worklife
    employee["YearsAtCompany"]=years
    employee["Gender"]=gender

    input_df=pd.DataFrame([employee])

    for col,le in label_encoders.items():

        if col in input_df.columns:

            input_df[col]=le.transform(input_df[col])

    input_df=input_df[model.feature_names_in_]

    prediction=model.predict(input_df)[0]

    probability=model.predict_proba(input_df)[0][1]

    probability=round(probability*100,2)

    st.divider()

    left, right = st.columns([2,1])

    with left:

        st.metric(
            "Current Attrition Risk",
            f"{probability}%"
        )

        st.progress(probability / 100)

    with right:

        if probability < 35:
            st.success("🟢 LOW RISK")

        elif probability < 70:
            st.warning("🟡 MEDIUM RISK")

        else:
            st.error("🔴 HIGH RISK")

    # ==========================
    # AI Recommendation
    # ==========================

    st.info(
        f"The model estimates a **{probability}% probability** that this employee may leave the organization."
    )

    if probability < 35:

        st.success("✅ Recommendation: No immediate HR intervention required.")

    elif probability < 70:

        st.warning("⚠️ Recommendation: Monitor the employee and consider engagement initiatives.")

    else:

        st.error("🚨 Recommendation: Immediate HR intervention recommended. Review workload, compensation, and employee satisfaction.")

elif page=="📈 Model Performance":

    st.header("📈 Model Performance")

    st.subheader("Random Forest Performance")

    c1,c2,c3,c4=st.columns(4)

    c1.metric(
        "Accuracy",
        "87%"
    )

    c2.metric(
        "Precision",
        "84%"
    )

    c3.metric(
        "Recall",
        "81%"
    )

    c4.metric(
        "F1 Score",
        "82%"
    )

    st.divider()

    st.subheader("Feature Importance")

    feature_importance=pd.DataFrame({

        "Feature":model.feature_names_in_,

        "Importance":model.feature_importances_

    })

    feature_importance=feature_importance.sort_values(

        "Importance",

        ascending=False

    ).head(10)

    fig=px.bar(

        feature_importance,

        x="Importance",

        y="Feature",

        orientation="h",

        color="Importance",

        title="Top 10 Important Features"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.divider()

    st.subheader("Model Summary")

    st.success("""
✅ Random Forest Classifier

✅ Trained on IBM HR Employee Attrition Dataset

✅ 30 Features

✅ Binary Classification

✅ Real-Time Prediction using Streamlit

✅ Predictive HR Analytics
""")
# ==========================================
# EXPLAIN AI
# ==========================================
# ==========================================
# EXPLAIN AI
# ==========================================

elif page == "🧠 Explain AI":

    st.header("Explainable AI (SHAP)")

    st.write(
        """
This section explains **why** the machine learning model predicted a particular employee's attrition risk using SHAP (SHapley Additive Explanations).
"""
    )

    # ------------------------------------------
    # GLOBAL SHAP EXPLANATION
    # ------------------------------------------

    shap_values = explainer(X_train)

    shap_attrition = shap.Explanation(
        values=shap_values.values[:, :, 1],
        base_values=shap_values.base_values[:, 1],
        data=X_train.values,
        feature_names=X_train.columns.tolist()
    )

    st.subheader("Global Feature Importance")

    fig, ax = plt.subplots(figsize=(12,6))

    shap.plots.bar(
        shap_attrition,
        max_display=10,
        show=False
    )

    st.pyplot(fig)

    st.divider()

    # ------------------------------------------
    # CHECK IF USER HAS PREDICTED AN EMPLOYEE
    # ------------------------------------------

    if "employee" not in st.session_state:

        st.info(
            "Please visit the **Predict Employee** page first and generate a prediction."
        )

    else:

        employee = st.session_state["employee"]
        probability = st.session_state["probability"]

        employee_df = pd.DataFrame([employee])

        # Encode categorical columns

        for col, le in label_encoders.items():

            if col in employee_df.columns:

                employee_df[col] = le.transform(employee_df[col])

        employee_df = employee_df[model.feature_names_in_]

        employee_shap = explainer(employee_df)

        employee_exp = shap.Explanation(
            values=employee_shap.values[:, :, 1],
            base_values=employee_shap.base_values[:, 1],
            data=employee_df.values,
            feature_names=employee_df.columns.tolist()
        )

        st.subheader("Local SHAP Explanation")

        fig2, ax2 = plt.subplots(figsize=(12,6))

        shap.plots.waterfall(
            employee_exp[0],
            max_display=10,
            show=False
        )

        st.pyplot(fig2)

        st.divider()
                # ==========================================
        # AI BUSINESS INTERPRETATION
        # ==========================================

        st.subheader("AI Business Interpretation")

        vals = employee_exp.values[0]

        importance = pd.DataFrame({
            "Feature": employee_df.columns,
            "Contribution": vals
        })

        importance["AbsoluteContribution"] = importance["Contribution"].abs()

        importance = importance.sort_values(
            by="AbsoluteContribution",
            ascending=False
        )

        positive = importance[
            importance["Contribution"] > 0
        ].head(5)

        negative = importance[
            importance["Contribution"] < 0
        ].head(5)

        feature_map = {

            "MonthlyIncome": "Monthly Income",

            "OverTime": "Overtime",

            "Age": "Employee Age",

            "YearsAtCompany": "Years at Company",

            "WorkLifeBalance": "Work-Life Balance",

            "JobSatisfaction": "Job Satisfaction",

            "StockOptionLevel": "Stock Option Level",

            "JobLevel": "Job Level",

            "DistanceFromHome": "Distance From Home",

            "BusinessTravel": "Business Travel",

            "TotalWorkingYears": "Total Working Years",

            "MaritalStatus": "Marital Status"

        }

        st.markdown("### Factors Increasing Attrition Risk")

        for _, row in positive.iterrows():

            feature = feature_map.get(
                row["Feature"],
                row["Feature"]
            )

            contribution = abs(row["Contribution"]) * 100

            st.write(
                f"• **{feature}** increased the predicted attrition risk by **{contribution:.1f}%**."
            )

        st.divider()

        st.markdown("### Factors Supporting Employee Retention")

        for _, row in negative.iterrows():

            feature = feature_map.get(
                row["Feature"],
                row["Feature"]
            )

            contribution = abs(row["Contribution"]) * 100

            st.write(
                f"• **{feature}** reduced the predicted attrition risk by **{contribution:.1f}%**."
            )

        st.divider()
                # ==========================================
        # EXECUTIVE SUMMARY
        # ==========================================

        st.subheader("Executive Summary")

        if probability < 35:
            risk_level = "Low"

        elif probability < 70:
            risk_level = "Medium"

        else:
            risk_level = "High"

        top_positive = feature_map.get(
            positive.iloc[0]["Feature"],
            positive.iloc[0]["Feature"]
        )

        top_negative = feature_map.get(
            negative.iloc[0]["Feature"],
            negative.iloc[0]["Feature"]
        )

        st.write(
            f"""
The machine learning model predicts an employee attrition probability of **{probability:.1f}%**, indicating a **{risk_level}** level of attrition risk.

The most influential factor increasing the predicted attrition risk is **{top_positive}**, while **{top_negative}** contributes the most toward employee retention.

The explanation is generated using **SHAP (SHapley Additive Explanations)**, enabling HR professionals to understand the key drivers behind the prediction and support transparent, data-driven retention decisions.
"""
        )

        st.divider()

        # ==========================================
        # HR RECOMMENDATIONS
        # ==========================================

        st.subheader("Recommended HR Actions")

        recommendations = []                                                             #12312321123123

        if employee["OverTime"] == "Yes":
            recommendations.append(
                "Reduce overtime and balance employee workload."
            )

        if employee["MonthlyIncome"] < 4000:
            recommendations.append(
                "Review employee compensation against market standards."
            )

        if employee["JobSatisfaction"] <= 2:
            recommendations.append(
                "Conduct one-on-one engagement meetings to improve job satisfaction."
            )

        if employee["WorkLifeBalance"] <= 2:
            recommendations.append(
                "Improve work-life balance through flexible work policies."
            )

        if employee["YearsAtCompany"] < 3:
            recommendations.append(
                "Strengthen onboarding, mentoring, and career development programs."
            )

        if len(recommendations) == 0:

            st.success(
                "No immediate HR intervention is recommended. Continue monitoring employee engagement and performance."
            )

        else:

            for i, recommendation in enumerate(recommendations, start=1):

                st.write(f"**{i}.** {recommendation}")

        st.divider()
                # ==========================================
        # FINAL PREDICTION SUMMARY
        # ==========================================

        st.subheader("Prediction Summary")

        col1, col2 = st.columns(2)


        st.progress(probability/100)

        st.divider()

        # ==========================================
        # MODEL INFORMATION
        # ==========================================

        with st.expander("Model Information"):

            st.write("""
### Machine Learning Model

**Algorithm**

- Random Forest Classifier

**Dataset**

- IBM HR Analytics Employee Attrition Dataset
- 1,470 employee records

**Features Used**

- 30 HR Features

**Model Accuracy**

- 87.76%

**Explainability**

- SHAP (SHapley Additive Explanations)

**Deployment**

- Streamlit Dashboard

**Libraries**

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Matplotlib
- SHAP
""")

        st.divider()

        # ==========================================
        # PROJECT HIGHLIGHTS
        # ==========================================

        st.subheader("Project Highlights")

        st.write("""
✔ Employee Attrition Prediction

✔ HR Decision Support Dashboard

✔ Interactive What-If Analysis

✔ Global SHAP Explainability

✔ Local SHAP Explainability

✔ Business Interpretation of Predictions

✔ Executive HR Summary

✔ Actionable HR Recommendations
""")

        st.divider()

        st.caption(
            "RetainAI | AI-Powered Employee Attrition Prediction & HR Decision Support System"
        )

# ==========================================
# ABOUT
# ==========================================

elif page == "ℹ About":

    st.header("About")

    st.write("""
RetainAI is an AI-powered HR Analytics platform that predicts employee attrition,
supports HR decision-making, and provides actionable retention insights using
Machine Learning.
""")