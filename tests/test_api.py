"""Async httpx API tests using a tiny synthetic RF + Autoencoder ModelBundle fixture."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import select

from sentinelai.api.app import create_app
from sentinelai.config import Settings
from sentinelai.db.models import FeedbackRecord
from sentinelai.inference.loader import ModelBundle, PreprocessBundle, _import_keras


def _build_tiny_bundle(tmp_path: Path) -> ModelBundle:
    raw_cols = ["Dst Port", "TotLen Fwd Pkts", "Fwd Pkt Len Max", "Pkt Len Mean"]
    rng = np.random.default_rng(11)

    # 3 separable clusters: 0=Benign (~0), 1=Bot (~50), 2=DDOS attack-HOIC (~100)
    x0 = rng.normal(0.0, 0.5, size=(30, 4))
    x1 = rng.normal(50.0, 1.0, size=(30, 4))
    x2 = rng.normal(100.0, 1.0, size=(30, 4))
    x = np.vstack([x0, x1, x2])
    y = np.array([0] * 30 + [1] * 30 + [2] * 30)

    train_df = pd.DataFrame(x, columns=raw_cols)
    pipe = Pipeline([("scale", StandardScaler())])
    z = pipe.fit_transform(train_df).astype(np.float32)

    rf = RandomForestClassifier(n_estimators=6, max_depth=4, random_state=42)
    rf.fit(z, y)

    keras = _import_keras()
    inp = keras.Input(shape=(4,))
    enc = keras.layers.Dense(2, activation="relu")(inp)
    dec = keras.layers.Dense(4)(enc)
    ae = keras.Model(inputs=inp, outputs=dec)
    ae.compile(optimizer="adam", loss="mse")
    ae.fit(z[:30], z[:30], epochs=3, batch_size=10, verbose=0)

    return ModelBundle(
        model_dir=tmp_path,
        preprocess=PreprocessBundle(pipe, raw_cols, raw_cols),
        supervised=rf,
        autoencoder=ae,
        raw_columns=raw_cols,
        feature_names=raw_cols,
        class_names=["Benign", "Bot", "DDOS attack-HOIC"],
        benign_class="Benign",
        benign_class_id=0,
        ae_threshold=0.05,
        file_hashes={"config.json": "synthetic-sha256"},
        model_version="synthetic-test-version-001",
        versions={"python": "3.13.1"},
        supervised_model_type="RandomForestClassifier",
        anomaly_detector_type="Autoencoder",
        supervised_test_metrics={"accuracy": 0.99, "macro_F1": 0.98},
        anomaly_test_metrics={"ROC_AUC": 0.91, "F1": 0.75},
        target_fpr=0.01,
    )


def _sample_csv_bytes() -> bytes:
    rows = [
        # 2 benign-like flows
        {"Flow ID": "f0", "Source IP": "10.0.0.1", "Destination IP": "10.0.0.2", "Timestamp": "t0",
         "Dst Port": 0.1, "TotLen Fwd Pkts": 0.2, "Fwd Pkt Len Max": 0.0, "Pkt Len Mean": 0.1},
        {"Flow ID": "f1", "Source IP": "10.0.0.2", "Destination IP": "10.0.0.2", "Timestamp": "t1",
         "Dst Port": -0.1, "TotLen Fwd Pkts": 0.1, "Fwd Pkt Len Max": 0.2, "Pkt Len Mean": 0.0},
        # 3 Bot-like flows
        {"Flow ID": "f2", "Source IP": "10.0.0.3", "Destination IP": "10.0.0.2", "Timestamp": "t2",
         "Dst Port": 50.0, "TotLen Fwd Pkts": 51.0, "Fwd Pkt Len Max": 49.5, "Pkt Len Mean": 50.2},
        {"Flow ID": "f3", "Source IP": "10.0.0.4", "Destination IP": "10.0.0.2", "Timestamp": "t3",
         "Dst Port": 49.8, "TotLen Fwd Pkts": 50.3, "Fwd Pkt Len Max": 50.1, "Pkt Len Mean": 49.9},
        {"Flow ID": "f4", "Source IP": "10.0.0.5", "Destination IP": "10.0.0.2", "Timestamp": "t4",
         "Dst Port": 50.5, "TotLen Fwd Pkts": 49.7, "Fwd Pkt Len Max": 50.4, "Pkt Len Mean": 50.1},
        # 2 DDoS-like flows
        {"Flow ID": "f5", "Source IP": "10.0.0.6", "Destination IP": "10.0.0.2", "Timestamp": "t5",
         "Dst Port": 100.0, "TotLen Fwd Pkts": 99.5, "Fwd Pkt Len Max": 100.2, "Pkt Len Mean": 100.1},
        {"Flow ID": "f6", "Source IP": "10.0.0.7", "Destination IP": "10.0.0.2", "Timestamp": "t6",
         "Dst Port": 100.4, "TotLen Fwd Pkts": 100.2, "Fwd Pkt Len Max": 99.9, "Pkt Len Mean": 100.3},
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def test_api_end_to_end_upload_pagination_sse_explain_feedback_and_pdf(tmp_path: Path) -> None:
    db_path = tmp_path / "test_sentinel.db"
    settings = Settings(
        MODEL_DIR=tmp_path,
        DB_URL=f"sqlite:///{db_path.as_posix()}",
        MAX_UPLOAD_BYTES=16 * 1024,
        REPORT_THRESHOLD=25.0,
        TOPK_EXPLAIN_FLOWS=10,
        TOPK_SHAP=4,
        SSE_BATCH_SIZE=2,
        SSE_DELAY_SECONDS=0.0,
    )
    bundle = _build_tiny_bundle(tmp_path)
    app = create_app(settings=settings, bundle=bundle)

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Dashboard static assets & Health / ModelInfo
                r_dash = await client.get("/")
                assert r_dash.status_code == 200
                assert "SentinelAI-X v2" in r_dash.text
                assert (await client.get("/app.js")).status_code == 200
                assert (await client.get("/styles.css")).status_code == 200

                r_health = await client.get("/api/health")
                assert r_health.status_code == 200
                health = r_health.json()
                assert health["model_version"] == "synthetic-test-version-001"
                assert health["num_classes"] == 3
                assert health["num_raw_columns"] == 4
                assert health["supervised_test_metrics"] == {"accuracy": 0.99, "macro_F1": 0.98}
                assert health["anomaly_test_metrics"] == {"ROC_AUC": 0.91, "F1": 0.75}

                r_info = await client.get("/api/v1/model-info")
                assert r_info.status_code == 200
                assert r_info.json()["file_hashes"] == {"config.json": "synthetic-sha256"}

                # 2. Invalid uploads
                r_bad_ext = await client.post(
                    "/api/scans", files={"file": ("bad.txt", b"a,b\n1,2\n", "text/plain")}
                )
                assert r_bad_ext.status_code == 400

                r_empty = await client.post(
                    "/api/scans", files={"file": ("empty.csv", b"   \n", "text/csv")}
                )
                assert r_empty.status_code == 400

                r_bin = await client.post(
                    "/api/scans", files={"file": ("bin.csv", b"a,b\n1,\x002\n", "text/csv")}
                )
                assert r_bin.status_code == 400

                r_big = await client.post(
                    "/api/scans",
                    files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 6000, "text/csv")},
                )
                assert r_big.status_code == 400

                # 3. Valid CSV upload
                r_up = await client.post(
                    "/api/scans",
                    files={"file": ("flows.csv", _sample_csv_bytes(), "text/csv")},
                )
                assert r_up.status_code == 201, r_up.text
                up_data = r_up.json()
                scan_id = up_data["scan_id"]
                assert up_data["summary"]["total_flows"] == 7
                assert up_data["summary"]["reported_alerts"] >= 5
                assert len(up_data["top_alerts"]) == up_data["summary"]["reported_alerts"]

                # 4. Scan detail + filtered/paginated alerts
                r_scan = await client.get(f"/api/scans/{scan_id}")
                assert r_scan.status_code == 200
                assert r_scan.json()["scan_id"] == scan_id

                r_page1 = await client.get(
                    f"/api/scans/{scan_id}/alerts", params={"offset": 0, "limit": 2}
                )
                r_page2 = await client.get(
                    f"/api/scans/{scan_id}/alerts", params={"offset": 2, "limit": 2}
                )
                assert r_page1.status_code == 200 and r_page2.status_code == 200
                p1, p2 = r_page1.json(), r_page2.json()
                assert len(p1["items"]) == 2
                assert len(p2["items"]) == 2
                assert {x["id"] for x in p1["items"]}.isdisjoint({x["id"] for x in p2["items"]})

                r_bot = await client.get(
                    f"/api/scans/{scan_id}/alerts",
                    params={"severity": "High", "class": "Bot"},
                )
                assert r_bot.status_code == 200
                bot_items = r_bot.json()["items"]
                assert len(bot_items) >= 1
                assert all(item["attack_class"] == "Bot" for item in bot_items)

                alert_id = bot_items[0]["id"]

                # 5. SSE stream in batches ending with done
                r_sse = await client.get(
                    f"/api/scans/{scan_id}/stream", params={"batch_size": 2, "delay_seconds": 0}
                )
                assert r_sse.status_code == 200
                assert "text/event-stream" in r_sse.headers["content-type"]
                sse_text = r_sse.text
                assert "event: batch\n" in sse_text
                assert sse_text.strip().splitlines()[-2] == "event: done"

                # 6. Alert explain (JSON + raw PNG)
                r_exp = await client.get(f"/api/alerts/{alert_id}/explain")
                assert r_exp.status_code == 200
                exp_json = r_exp.json()
                assert len(exp_json["explanation"]["items"]) > 0
                png_bytes = base64.b64decode(exp_json["waterfall_png_base64"])
                assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

                r_png = await client.get(
                    f"/api/alerts/{alert_id}/explain", params={"format": "png"}
                )
                assert r_png.status_code == 200
                assert r_png.content.startswith(b"\x89PNG\r\n\x1a\n")

                # 7. Feedback persistence
                r_fb = await client.post(
                    f"/api/alerts/{alert_id}/feedback",
                    json={"label": "TP", "analyst_note": "Confirmed Bot traffic"},
                )
                assert r_fb.status_code == 201
                fb_id = r_fb.json()["id"]

                with app.state.session_factory() as db:
                    saved = db.scalars(
                        select(FeedbackRecord).where(FeedbackRecord.id == fb_id)
                    ).one()
                    assert saved.label == "TP"
                    assert saved.analyst_note == "Confirmed Bot traffic"
                    assert saved.alert_id == alert_id

                # 8. ReportLab PDF generation
                r_pdf = await client.get(f"/api/scans/{scan_id}/report.pdf")
                assert r_pdf.status_code == 200
                assert r_pdf.headers["content-type"] == "application/pdf"
                assert r_pdf.content.startswith(b"%PDF-")

    asyncio.run(scenario())
