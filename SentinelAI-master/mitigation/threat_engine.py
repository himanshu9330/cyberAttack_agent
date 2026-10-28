import numpy as np

class ThreatEngine:
    def __init__(self):
        pass

    def calculate_risk_score(self, prediction, anomaly_flag):
        """
        Combines ML prediction + anomaly detection into a single risk score
        """

        base_score = 0

        # =========================
        # Known attack from XGBoost
        # =========================
        if prediction != 0:  # assuming 0 = BENIGN
            base_score += 70

        # =========================
        # Unknown anomaly from Isolation Forest
        # =========================
        if anomaly_flag == -1:
            base_score += 30

        return min(base_score, 100)

    def get_severity(self, score):
        if score < 30:
            return "LOW"
        elif score < 60:
            return "MEDIUM"
        elif score < 85:
            return "HIGH"
        else:
            return "CRITICAL"

    def explain(self, prediction, score, severity):
        if prediction == 0:
            return "Normal network behavior detected."

        explanation = f"""
Suspicious network activity detected.

- ML Classification: Attack
- Risk Score: {score}/100
- Severity: {severity}

Possible indicators:
- Abnormal packet flow patterns
- Deviations from baseline behavior
- Potential intrusion signatures detected
        """

        return explanation

    def recommend_action(self, severity):
        actions = {
            "LOW": "Monitor traffic and log activity.",
            "MEDIUM": "Increase logging and apply rate limiting.",
            "HIGH": "Block suspicious IPs temporarily.",
            "CRITICAL": "Trigger auto-mitigation and isolate node."
        }

        return actions.get(severity, "No action required.")