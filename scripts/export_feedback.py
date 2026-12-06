"""Export analyst TP/FP feedback from SQLAlchemy database to CSV for retraining."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sqlalchemy import select

from sentinelai.config import load_settings
from sentinelai.db.models import AlertRecord, FeedbackRecord
from sentinelai.db.session import create_db_engine
from sqlalchemy.orm import Session


EXPORT_COLUMNS: tuple[str, ...] = (
    "feedback_id",
    "alert_id",
    "scan_id",
    "row_index",
    "flow_id",
    "source_ip",
    "destination_ip",
    "timestamp",
    "verdict",
    "attack_class",
    "rf_class",
    "rf_confidence",
    "anomaly_score",
    "risk_score",
    "severity",
    "label",
    "analyst_note",
    "created_at",
)


def export_feedback_csv(db_url: str, out_path: Path) -> int:
    """Query joined feedback + alert rows and write them to `out_path`."""
    engine = create_db_engine(db_url)
    try:
        with Session(engine) as db:
            stmt = (
                select(FeedbackRecord, AlertRecord)
                .join(AlertRecord, FeedbackRecord.alert_id == AlertRecord.id)
                .order_by(FeedbackRecord.created_at.asc())
            )
            rows = db.execute(stmt).all()
    finally:
        engine.dispose()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EXPORT_COLUMNS))
        writer.writeheader()
        for fb, alert in rows:
            writer.writerow(
                {
                    "feedback_id": fb.id,
                    "alert_id": alert.id,
                    "scan_id": alert.scan_id,
                    "row_index": alert.row_index,
                    "flow_id": alert.flow_id or "",
                    "source_ip": alert.source_ip or "",
                    "destination_ip": alert.destination_ip or "",
                    "timestamp": alert.timestamp or "",
                    "verdict": alert.verdict,
                    "attack_class": alert.attack_class,
                    "rf_class": alert.rf_class,
                    "rf_confidence": alert.rf_confidence,
                    "anomaly_score": alert.anomaly_score,
                    "risk_score": alert.risk_score,
                    "severity": alert.severity,
                    "label": fb.label,
                    "analyst_note": fb.analyst_note,
                    "created_at": fb.created_at.isoformat(),
                }
            )
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export analyst TP/FP feedback to CSV.")
    parser.add_argument("--db-url", default=None, help="SQLAlchemy DB URL (defaults to settings.DB_URL).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/feedback_export.csv"),
        help="Output CSV path.",
    )
    args = parser.parse_args(argv)
    db_url = args.db_url or load_settings().DB_URL
    count = export_feedback_csv(db_url, args.out)
    print(f"Exported {count} feedback record(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
