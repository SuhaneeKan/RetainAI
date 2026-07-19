from utils.constants import FEATURE_INFO

AI_ACTIONS = {

    "OverTime": {
        "condition": lambda row: row["OverTime"] == "Yes",
        "recommendation": "Reduce overtime workload and redistribute tasks."
    },

    "MonthlyIncome": {
        "condition": lambda row: row["MonthlyIncome"] < 4000,
        "recommendation": "Review employee compensation against market standards."
    },

    "JobSatisfaction": {
        "condition": lambda row: row["JobSatisfaction"] <= 2,
        "recommendation": "Conduct one-on-one engagement meetings."
    },

    "WorkLifeBalance": {
        "condition": lambda row: row["WorkLifeBalance"] <= 2,
        "recommendation": "Introduce flexible work arrangements."
    },

    "EnvironmentSatisfaction": {
        "condition": lambda row: row["EnvironmentSatisfaction"] <= 2,
        "recommendation": "Improve workplace environment and facilities."
    },

    "RelationshipSatisfaction": {
        "condition": lambda row: row["RelationshipSatisfaction"] <= 2,
        "recommendation": "Encourage manager check-ins and mentorship."
    },

    "YearsAtCompany": {
        "condition": lambda row: row["YearsAtCompany"] > 8,
        "recommendation": "Discuss career progression opportunities."
    },

    "DistanceFromHome": {
        "condition": lambda row: row["DistanceFromHome"] > 20,
        "recommendation": "Consider hybrid work or transportation support."
    },

    "StockOptionLevel": {
        "condition": lambda row: row["StockOptionLevel"] == 0,
        "recommendation": "Review long-term incentives and stock options."
    }

}


def generate_ai_recommendations(employee_row, shap_values, top_n=3):

    feature_impacts = {
        feature: abs(float(value))
        for feature, value in zip(employee_row.index, shap_values)
    }

    sorted_features = sorted(
        feature_impacts.items(),
        key=lambda x: x[1],
        reverse=True
    )

    drivers = []
    recommendations = []

    for feature, impact in sorted_features:

        if feature not in AI_ACTIONS:
            continue

        rule = AI_ACTIONS[feature]

        if rule["condition"](employee_row):

            drivers.append({
                "feature": feature,
                "impact": impact
            })

            recommendations.append({
                "feature": feature,
                "recommendation": rule["recommendation"]
            })

        if len(drivers) >= top_n:
            break

    return drivers, recommendations