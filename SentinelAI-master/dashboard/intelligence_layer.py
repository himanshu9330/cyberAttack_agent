import pandas as pd
from collections import Counter
import io, base64, json
from datetime import datetime


ATTACK_NAMES = {
    0:  "BENIGN",
    1:  "Bot",
    2:  "DDoS",
    3:  "DoS GoldenEye",
    4:  "DoS Hulk",
    5:  "DoS Slowhttptest",
    6:  "DoS slowloris",
    7:  "FTP-Patator",
    8:  "Heartbleed",
    9:  "Infiltration",
    10: "PortScan",
    11: "SSH-Patator",
    12: "Web Attack Brute Force",
    13: "Web Attack SQL Injection",
    14: "Web Attack XSS",
}


class SOCIntelligenceLayer:

    def __init__(self):
        self.attack_summary = {}
        self.alerts = []
        self.timeline = []

    # ── MODEL METRICS (STATIC) ──────────────────────────────
    def get_model_metrics(self):
        return {
            "model":        "XGBoost + Isolation Forest",
            "accuracy":     0.9977,
            "f1_score":     0.99,
            "dataset_size": "2.5M flows",
            "features":     79,
        }

    # ── ATTACK AGGREGATION ──────────────────────────────────
    def generate_attack_summary(self, predictions):
        summary = {}
        for p in predictions:
            label = ATTACK_NAMES.get(int(p), f"Class {p}")
            summary[label] = summary.get(label, 0) + 1
        self.attack_summary = summary
        return summary

    # ── CHART DATA (for Chart.js in frontend) ───────────────
    def generate_chart_data(self, predictions):
        """Return JSON-serialisable dict for Chart.js bar/doughnut."""
        summary = {}
        for p in predictions:
            label = ATTACK_NAMES.get(int(p), f"Class {p}")
            summary[label] = summary.get(label, 0) + 1

        COLOR_MAP = {
            "BENIGN":        "rgba(0,255,157,0.75)",
            "DDoS":          "rgba(255,45,85,0.75)",
            "DoS GoldenEye": "rgba(255,112,67,0.75)",
            "DoS Hulk":      "rgba(255,80,50,0.75)",
            "Bot":           "rgba(255,214,0,0.75)",
            "PortScan":      "rgba(0,170,255,0.75)",
        }
        labels = list(summary.keys())
        counts = list(summary.values())
        colors = [COLOR_MAP.get(l, "rgba(120,120,200,0.75)") for l in labels]

        return {
            "labels": labels,
            "counts": counts,
            "colors": colors,
        }

    # ── ALERT ENGINE ─────────────────────────────────────────
    def generate_alerts(self, predictions, anomalies):
        alerts = []
        for p, a in zip(predictions, anomalies):
            label = ATTACK_NAMES.get(int(p), f"Class {p}")
            
            if p != 0 and a == -1:
                alerts.append({
                    "severity": "CRITICAL",
                    "message": f"Confirmed attack — {label} (anomaly confirmed)"
                })
            elif p != 0:
                alerts.append({
                    "severity": "MEDIUM",      # Changed to MEDIUM
                    "message": f"Suspicious traffic — {label}"
                })
        
        self.alerts = alerts
        return alerts[:30]   # limit number of alerts

    # ── PIPELINE TIMELINE ────────────────────────────────────
    def generate_timeline(self):
        self.timeline = [
            "Data loaded & validated",
            "Feature cleaning completed",
            "Feature engineering applied",
            "XGBoost inference executed",
            "Isolation Forest anomaly detection",
            "Risk scoring completed",
            "SOC intelligence layer applied",
        ]
        return self.timeline

    # ── SHAP MINI ────────────────────────────────────────────
    def simplify_shap(self, feature_dict):
        sorted_features = sorted(
            feature_dict.items(),
            key=lambda x: abs(x[1]) if isinstance(x[1], (int, float)) else 0,
            reverse=True,
        )
        return [{"feature": k, "impact": v} for k, v in sorted_features[:5]]

    # ── PDF REPORT DATA ──────────────────────────────────────
    def build_report_data(self, result):
        """Return a plain dict that app.py passes to the PDF route."""
        return {
            "generated_at":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "risk_score":    result.get("risk_score"),
            "severity":      result.get("severity"),
            "prediction":    result.get("prediction"),
            "anomaly":       result.get("anomaly"),
            "explanation":   result.get("prediction_explanation"),
            "metrics":       result.get("model_metrics"),
            "attack_summary":result.get("attack_summary"),
            "alerts":        result.get("alerts", [])[:20],   # cap at 20
            "timeline":      result.get("timeline"),
            "shap_min":      result.get("shap_min"),
        }
