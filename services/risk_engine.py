
def assess_risk(row, machine_prob, disruption_prob):
    risks = {
        "Machine Failure": max(
            machine_prob * 100,
            min(100, row["tool_wear"] / 210 * 70),
            min(100, row["vibration"] / 9 * 70),
            min(100, row["temperature"] / 80 * 70)
        ),
        "Material Shortage": 100 - row["stock_percentage"],
        "Workforce Shortage": 100 - row["workforce_percentage"],
        "Quality Deviation": min(100, row["defect_rate"] / 6 * 70),
        "Maintenance": min(100, row["last_maintenance_days"] / 60 * 70),
        "Production Delay": max(
            0, 100 * (1 - row["actual_output"] / row["target_output"])
        )
    }

    score = max(max(risks.values()), disruption_prob * 100)

    level = "HIGH" if score >= 70 else "MEDIUM" if score >= 40 else "LOW"

    actions = {
        "Machine Failure": (
            "Inspect temperature, vibration and cutting tools.",
            "Maintenance"
        ),
        "Material Shortage": (
            "Reorder raw materials and contact suppliers.",
            "Supply Chain"
        ),
        "Workforce Shortage": (
            "Reallocate workers and adjust shift schedules.",
            "Human Resources"
        ),
        "Quality Deviation": (
            "Inspect defective components and machining parameters.",
            "Quality Control"
        ),
        "Maintenance": (
            "Schedule preventive maintenance.",
            "Maintenance"
        ),
        "Production Delay": (
            "Identify bottlenecks and reschedule production.",
            "Production"
        )
    }

    alerts = []

    for name, value in sorted(
        risks.items(), key=lambda x: x[1], reverse=True
    ):
        if value >= 40:
            alerts.append({
                "Risk": name,
                "Score": round(value, 2),
                "Severity": "HIGH" if value >= 70 else "MEDIUM",
                "Action": actions[name][0],
                "Department": actions[name][1]
            })

    units = max(0, row["target_output"] - row["actual_output"])

    return score, level, risks, alerts, units
