import streamlit as st

def render_driver_card(driver):

    DRIVER_DETAILS = {

        "Compensation": {
            "icon": "💰",
            "title": "Compensation",
            "impact": "🟡 Medium Impact",
            "description": "Competitive salaries improve employee retention."
        },

        "Overtime": {
            "icon": "🔥",
            "title": "Overtime",
            "impact": "🔴 High Impact",
            "description": "Frequent overtime increases burnout risk."
        },

        "Job Satisfaction": {
            "icon": "😊",
            "title": "Job Satisfaction",
            "impact": "🟡 Medium Impact",
            "description": "Satisfied employees are less likely to resign."
        }

    }

    details = DRIVER_DETAILS.get(
        driver,
        {
            "icon": "📌",
            "title": driver,
            "impact": "🟢 Low Impact",
            "description": "AI identified this as a retention factor."
        }
    )

    st.markdown(f"""
    <div style="
        background:white;
        padding:20px;
        border-radius:15px;
        text-align:center;
        box-shadow:0 4px 12px rgba(0,0,0,0.08);
        height:220px;
    ">

    <div style="font-size:40px">
        {details['icon']}
    </div>

    <h3>{details['title']}</h3>

    <b>{details['impact']}</b>

    <hr>

    <p>{details['description']}</p>

    </div>
    """,
    unsafe_allow_html=True)