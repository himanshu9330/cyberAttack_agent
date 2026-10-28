import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use('Agg')          # MUST be before any other matplotlib import
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from dashboard.intelligence_layer import SOCIntelligenceLayer
import pandas as pd
import joblib
import shap
import json
import time
import io

# ── PDF ────────────────────────────────────────────────────────────────────────
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable)
    from reportlab.lib.units import cm
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# ── INIT ────────────────────────────────────────────────────────────────────────
soc = SOCIntelligenceLayer()
app = Flask(__name__)

BASE_DIR  = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "xgboost_model.pkl"
ISO_PATH   = BASE_DIR / "models" / "isolation_forest.pkl"
SHAP_PATH  = BASE_DIR / "dashboard" / "static" / "shap.png"

xgb_model = joblib.load(MODEL_PATH)
iso_model  = joblib.load(ISO_PATH)
feature_names = xgb_model.get_booster().feature_names

# ── HELPERS ─────────────────────────────────────────────────────────────────────
class ThreatEngine:
    def calculate_risk_score(self, prediction, anomaly):
        """Calculate risk score (0-100)"""
        if prediction == 0:                    
            return 15
        elif anomaly == -1:                    
            return 85
        else:                                  
            return 55

    def get_severity(self, score):
        """3-Level Severity"""
        if score >= 75:
            return "CRITICAL"   
        elif score >= 40:
            return "MEDIUM"     
        else:
            return "LOW"        
engine = ThreatEngine()

ATTACK_LABELS = {
    0: "Normal traffic (BENIGN)",
    1: "Bot activity",
    2: "DDoS attack",
    3: "DoS GoldenEye",
    4: "DoS Hulk",
    10: "Port scan",
}

def explain_prediction(pred):
    return ATTACK_LABELS.get(pred, "Unknown traffic")

def align_features(df):
    return df.reindex(columns=feature_names).fillna(0)


# ── MAIN ROUTE ──────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        file    = request.files["file"]
        df      = pd.read_csv(file)
        df_clean = align_features(df.drop(columns=["Label"], errors="ignore"))

        sample     = df_clean.head(1)
        prediction = int(xgb_model.predict(sample)[0])
        anomaly    = int(iso_model.predict(sample)[0])

        risk_score = engine.calculate_risk_score(prediction, anomaly)
        severity   = engine.get_severity(risk_score)

        sample_dict  = sample.iloc[0].to_dict()
        top_features = dict(sorted(
            sample_dict.items(),
            key=lambda x: abs(x[1]) if isinstance(x[1], (int, float)) else 0,
            reverse=True,
        )[:8])

        # SHAP
        explainer   = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(sample)
        plt.figure()
        shap.summary_plot(shap_values, sample, show=False)
        plt.tight_layout()
        plt.savefig(SHAP_PATH, bbox_inches="tight", dpi=120)
        plt.close()

        # SOC layer — full dataset
        predictions = xgb_model.predict(df_clean).tolist()
        anomalies   = iso_model.predict(df_clean).tolist()

        result = {
            "prediction":            prediction,
            "anomaly":               anomaly,
            "risk_score":            risk_score,
            "severity":              severity,
            "prediction_explanation":explain_prediction(prediction),
            "features":              sample_dict,
            "top_features":          top_features,
            "dataset_preview":       df.head(5).to_dict(orient="records"),
            "shap_image":            "static/shap.png",
            "model_metrics":         soc.get_model_metrics(),
            "attack_summary":        soc.generate_attack_summary(predictions),
            "chart_data":            soc.generate_chart_data(predictions),
            "alerts":                soc.generate_alerts(predictions, anomalies),
            "timeline":              soc.generate_timeline(),
            "shap_min":              soc.simplify_shap(sample_dict),
            "logs": [
                "Dataset loaded",
                f"Total rows: {len(df)}",
                "Feature alignment completed",
                "XGBoost inference executed",
                "Isolation Forest executed",
                "SHAP explainability computed",
                "SOC intelligence layer applied",
            ],
        }

        # store for PDF export (session-like, single-user demo)
        app.config["LAST_RESULT"] = soc.build_report_data(result)

    return render_template("index.html", result=result,
                           pdf_available=PDF_AVAILABLE)


# ── REALTIME STREAM ──────────────────────────────────────────────────────────────
# POST /stream  — accepts the CSV, streams SSE events row-by-row
@app.route("/stream", methods=["POST"])
def stream():
    file = request.files["file"]
    df   = pd.read_csv(file)
    df_clean = align_features(df.drop(columns=["Label"], errors="ignore"))

    def generate():
        for i in range(min(len(df_clean), 200)):   # cap at 200 rows for demo
            row     = df_clean.iloc[[i]]
            pred    = int(xgb_model.predict(row)[0])
            anom    = int(iso_model.predict(row)[0])
            score   = engine.calculate_risk_score(pred, anom)
            sev     = engine.get_severity(score)
            label   = explain_prediction(pred)
            payload = json.dumps({
                "row":       i + 1,
                "total":     min(len(df_clean), 200),
                "pred":      pred,
                "anom":      anom,
                "score":     score,
                "severity":  sev,
                "label":     label,
            })
            yield f"data: {payload}\n\n"
            time.sleep(0.08)   # 80ms between rows → smooth animation

        yield "data: {\"done\": true}\n\n"

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                              "X-Accel-Buffering": "no"})


# ── PDF EXPORT ────────────────────────────────────────────────────────────────────
@app.route("/export-pdf")
def export_pdf():
    if not PDF_AVAILABLE:
        return "ReportLab not installed. Run: pip install reportlab", 500

    data = app.config.get("LAST_RESULT")
    if not data:
        return "No scan results available. Run a scan first.", 400

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle("title", parent=styles["Title"],
                                 fontSize=22, textColor=colors.HexColor("#00aaff"),
                                 spaceAfter=6)
    h2_style    = ParagraphStyle("h2", parent=styles["Heading2"],
                                 fontSize=13, textColor=colors.HexColor("#00e5ff"),
                                 spaceBefore=14, spaceAfter=4)
    body_style  = ParagraphStyle("body", parent=styles["Normal"],
                                 fontSize=10, textColor=colors.HexColor("#333333"),
                                 leading=16)
    mono_style  = ParagraphStyle("mono", parent=styles["Code"],
                                 fontSize=9, textColor=colors.HexColor("#222222"),
                                 backColor=colors.HexColor("#f0f4f8"), leading=14)

    SEV_COLORS = {
        "CRITICAL": colors.HexColor("#ff2d55"),
        "HIGH":     colors.HexColor("#ff7043"),
        "MEDIUM":   colors.HexColor("#ffd600"),
        "LOW":      colors.HexColor("#00c853"),
    }

    story = []

    # ── HEADER ──
    story.append(Paragraph("🛡️ SentinelAI — SOC Incident Report", title_style))
    story.append(Paragraph(f"Generated: {data['generated_at']}", body_style))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=colors.HexColor("#00aaff"), spaceAfter=12))

    # ── SUMMARY TABLE ──
    story.append(Paragraph("Executive Summary", h2_style))
    sev_color = SEV_COLORS.get(data["severity"], colors.grey)
    summary_data = [
        ["Field", "Value"],
        ["Risk Score",  str(data["risk_score"]) + " / 100"],
        ["Severity",    data["severity"]],
        ["Prediction",  str(data["prediction"])],
        ["Anomaly Flag",str(data["anomaly"])],
        ["Classification", data["explanation"]],
    ]
    tbl = Table(summary_data, colWidths=[5*cm, 12*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), colors.HexColor("#0a1628")),
        ("TEXTCOLOR",   (0,0), (-1,0), colors.HexColor("#00aaff")),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,0), 10),
        ("BACKGROUND",  (0,1), (-1,-1), colors.HexColor("#f5f8ff")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f5f8ff"),colors.white]),
        ("GRID",        (0,0), (-1,-1), 0.5, colors.HexColor("#ccddee")),
        ("FONTSIZE",    (0,1), (-1,-1), 9),
        ("TOPPADDING",  (0,0), (-1,-1), 6),
        ("BOTTOMPADDING",(0,0),(-1,-1), 6),
        ("TEXTCOLOR",   (1,2), (1,2), sev_color),
        ("FONTNAME",    (1,2), (1,2), "Helvetica-Bold"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.4*cm))

    # ── MODEL METRICS ──
    m = data["metrics"]
    story.append(Paragraph("Model Performance", h2_style))
    met_data = [
        ["Model",    m["model"]],
        ["Accuracy", str(m["accuracy"])],
        ["F1 Score", str(m["f1_score"])],
        ["Dataset",  m["dataset_size"]],
        ["Features", str(m["features"])],
    ]
    tbl2 = Table(met_data, colWidths=[5*cm, 12*cm])
    tbl2.setStyle(TableStyle([
        ("GRID",       (0,0),(-1,-1), 0.5, colors.HexColor("#ccddee")),
        ("BACKGROUND", (0,0),( 0,-1), colors.HexColor("#eef4fb")),
        ("FONTNAME",   (0,0),( 0,-1), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0),(-1,-1), 9),
        ("TOPPADDING", (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    story.append(tbl2)
    story.append(Spacer(1, 0.4*cm))

    # ── ATTACK SUMMARY ──
    if data.get("attack_summary"):
        story.append(Paragraph("Attack Class Distribution", h2_style))
        atk_data = [["Attack Class", "Count"]] + [
            [str(k), str(v)] for k, v in data["attack_summary"].items()
        ]
        tbl3 = Table(atk_data, colWidths=[10*cm, 7*cm])
        tbl3.setStyle(TableStyle([
            ("BACKGROUND", (0,0),(-1,0), colors.HexColor("#0a1628")),
            ("TEXTCOLOR",  (0,0),(-1,0), colors.HexColor("#00aaff")),
            ("FONTNAME",   (0,0),(-1,0), "Helvetica-Bold"),
            ("GRID",       (0,0),(-1,-1), 0.5, colors.HexColor("#ccddee")),
            ("FONTSIZE",   (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f5f8ff"),colors.white]),
            ("TOPPADDING", (0,0),(-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ]))
        story.append(tbl3)
        story.append(Spacer(1, 0.4*cm))

    # ── ALERTS ──
    if data.get("alerts"):
        story.append(Paragraph(f"SOC Alerts (showing {len(data['alerts'])})", h2_style))
        for alert in data["alerts"]:
            c = SEV_COLORS.get(alert["severity"], colors.grey)
            hex_color = c.hexval()
            if not hex_color.startswith("#"):
             hex_color = "#" + hex_color
            story.append(Paragraph(
                f'<font color="{hex_color}"><b>[{alert["severity"]}]</b></font> '
                f'{alert["message"]}',
                body_style))
        story.append(Spacer(1, 0.4*cm))

    # ── SHAP MINI ──
    if data.get("shap_min"):
        story.append(Paragraph("Top SHAP Feature Impacts", h2_style))
        shap_data = [["Feature", "Impact Value"]] + [
            [f["feature"], str(round(f["impact"], 6))]
            for f in data["shap_min"]
        ]
        tbl4 = Table(shap_data, colWidths=[12*cm, 5*cm])
        tbl4.setStyle(TableStyle([
            ("BACKGROUND", (0,0),(-1,0), colors.HexColor("#0a1628")),
            ("TEXTCOLOR",  (0,0),(-1,0), colors.HexColor("#00aaff")),
            ("FONTNAME",   (0,0),(-1,0), "Helvetica-Bold"),
            ("GRID",       (0,0),(-1,-1), 0.5, colors.HexColor("#ccddee")),
            ("FONTSIZE",   (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f5f8ff"),colors.white]),
            ("TOPPADDING", (0,0),(-1,-1), 5),
            ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ]))
        story.append(tbl4)
        story.append(Spacer(1, 0.4*cm))

    # ── PIPELINE ──
    story.append(Paragraph("Pipeline Timeline", h2_style))
    for step in (data.get("timeline") or []):
        story.append(Paragraph(f"✔ {step}", body_style))

    story.append(Spacer(1, 0.6*cm))
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#ccddee")))
    story.append(Paragraph(
        "SentinelAI SOC Platform — Confidential Report — Auto-generated",
        ParagraphStyle("footer", parent=styles["Normal"],
                       fontSize=8, textColor=colors.grey, alignment=1)))

    doc.build(story)
    buf.seek(0)
    return Response(buf,
                    mimetype="application/pdf",
                    headers={"Content-Disposition":
                             f"attachment; filename=sentinelai_report_{data['generated_at'][:10]}.pdf"})


if __name__ == "__main__":
    app.run(debug=True)
