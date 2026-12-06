"""ReportLab PDF incident report builder backed by real scan data and model metrics."""

from __future__ import annotations

import io
from collections.abc import Sequence

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from sentinelai.db.models import AlertRecord, IncidentRecord, ScanRecord
from sentinelai.decision.explain import plot_waterfall
from sentinelai.inference.loader import ModelBundle
from sentinelai.schemas import FlowExplanation


def _styled_table(rows: list[list[str]], col_widths: list[float] | None = None) -> Table:
    tbl = Table(rows, colWidths=col_widths, hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def build_scan_report_pdf(
    *,
    scan: ScanRecord,
    incidents: Sequence[IncidentRecord],
    top_alerts: Sequence[AlertRecord],
    bundle: ModelBundle,
    max_charts: int = 3,
) -> bytes:
    """Render a PDF summary report for `scan` using real model metrics and SHAP/AE charts."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"SentinelAI-X Scan Report {scan.id}",
    )
    styles = getSampleStyleSheet()
    h2 = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        spaceBefore=10,
        spaceAfter=6,
        textColor=colors.HexColor("#111827"),
    )

    created_str = scan.created_at.isoformat() if scan.created_at else "N/A"
    story: list[object] = [
        Paragraph("SentinelAI-X v2 — Network Intrusion Scan Report", styles["Title"]),
        Spacer(1, 6),
        Paragraph(
            f"<b>Scan ID:</b> {scan.id}<br/>"
            f"<b>Filename:</b> {scan.filename}<br/>"
            f"<b>Created:</b> {created_str}<br/>"
            f"<b>Models:</b> {bundle.supervised_model_type} + {bundle.anomaly_detector_type} "
            f"(AE threshold: {bundle.ae_threshold:.6f})<br/>"
            f"<b>Model Version:</b> {scan.model_version}",
            styles["Normal"],
        ),
        Spacer(1, 10),
    ]

    # 1. Scan Summary & Severity Counts
    story.append(Paragraph("1. Scan Overview & Severity Counts", h2))
    overview_rows = [
        ["Metric", "Value"],
        ["Total Flows", str(scan.total_flows)],
        ["Reported Alerts", str(scan.reported_alerts)],
        ["Possible Zero-Day Flows", str(scan.possible_zero_day_count)],
    ]
    for sev_label, count in sorted(scan.severity_counts.items()):
        overview_rows.append([f"Severity: {sev_label}", str(count)])
    for cls_label, count in sorted(scan.class_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
        overview_rows.append([f"Class: {cls_label}", str(count)])
    story.append(_styled_table(overview_rows, col_widths=[3.4 * inch, 3.6 * inch]))

    # 2. Real Model Evaluation Metrics from config.json / metrics.json (zero hardcoded numbers)
    story.append(Paragraph("2. Trained Model Evaluation Metrics (from config.json)", h2))
    metric_rows: list[list[str]] = [["Model", "Metric", "Value"]]
    for metric_name, val in bundle.supervised_test_metrics.items():
        metric_rows.append([bundle.supervised_model_type, metric_name, f"{val:.4f}"])
    for metric_name, val in bundle.anomaly_test_metrics.items():
        metric_rows.append([bundle.anomaly_detector_type, metric_name, f"{val:.4f}"])
    if bundle.target_fpr is not None:
        metric_rows.append(["Calibration", "target_fpr", f"{bundle.target_fpr:.4f}"])
    if len(metric_rows) == 1:
        metric_rows.append(["N/A", "No evaluation metrics found in config.json/metrics.json", "-"])
    story.append(_styled_table(metric_rows, col_widths=[2.4 * inch, 2.6 * inch, 2.0 * inch]))

    # 3. Top Incidents
    story.append(Paragraph("3. Top Incidents", h2))
    if incidents:
        inc_rows = [["Title", "Severity", "Alerts", "Max Risk", "Source IPs"]]
        for inc in incidents[:10]:
            ips = ", ".join(inc.source_ips[:4]) if inc.source_ips else "-"
            inc_rows.append(
                [inc.title, inc.severity, str(inc.alert_count), str(inc.max_risk_score), ips]
            )
        story.append(
            _styled_table(
                inc_rows,
                col_widths=[2.2 * inch, 0.9 * inch, 0.7 * inch, 0.8 * inch, 2.4 * inch],
            )
        )
    else:
        story.append(Paragraph("No incidents exceeded REPORT_THRESHOLD in this scan.", styles["Normal"]))

    # 4. Feature Drift Summary (PSI > 0.2)
    story.append(Paragraph("4. Feature Drift Summary (PSI)", h2))
    drift = scan.drift_summary or {}
    drifted_list = drift.get("drifted_features") or []
    psi_thr = drift.get("psi_threshold", 0.2)
    max_psi = drift.get("max_psi", 0.0)
    if drifted_list:
        drift_rows = [["Feature", f"PSI (threshold > {psi_thr})"]]
        for item in drifted_list[:12]:
            drift_rows.append([str(item["feature"]), f"{float(item['psi']):.4f}"])
        story.append(_styled_table(drift_rows, col_widths=[4.6 * inch, 2.4 * inch]))
    elif drift:
        story.append(
            Paragraph(
                f"No features exceeded PSI threshold {psi_thr} (max PSI observed: {float(max_psi):.4f}).",
                styles["Normal"],
            )
        )
    else:
        story.append(Paragraph("No drift profile recorded for this scan.", styles["Normal"]))

    # 5. Feature Attribution Charts (TreeSHAP / AE Reconstruction)
    explained_alerts = [a for a in top_alerts if a.explanation and a.explanation.get("items")][:max_charts]
    if explained_alerts:
        story.append(Paragraph("5. Top Alert Feature Attribution Charts", h2))
        for alert in explained_alerts:
            expl = FlowExplanation.model_validate(alert.explanation)
            chart_title = (
                f"Alert {alert.id[:8]} | {alert.attack_class} | "
                f"Risk={alert.risk_score} ({alert.severity}) | {expl.method}"
            )
            png_bytes = plot_waterfall(expl, title=chart_title)
            img = Image(io.BytesIO(png_bytes), width=6.6 * inch, height=3.4 * inch)
            story.append(img)
            story.append(Spacer(1, 6))

    doc.build(story)
    return buf.getvalue()
