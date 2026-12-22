import time


def test_health(client):
    r = client.get("/api/system/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_analyze_and_history_roundtrip(client):
    r = client.post("/api/analyze", json={"text": "I love this, thanks team!", "explain": False})
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"]["label"] == "positive"
    assert {"emotion", "irony", "toxicity", "aspects", "keywords", "stats", "sentences"} <= body.keys()

    hist = client.get("/api/history").json()
    assert hist["total"] >= 1 and hist["items"][0]["id"] == body["id"]
    assert client.get(f"/api/history/{body['id']}").json()["sentiment"]["label"] == "positive"
    assert client.get("/api/history/stats").json()["total"] >= 1
    assert client.delete(f"/api/history/{body['id']}").status_code == 204
    assert client.get(f"/api/history/{body['id']}").status_code == 404


def test_validation_errors(client):
    assert client.post("/api/analyze", json={"text": "   "}).status_code == 422
    assert client.post("/api/analyze", json={"text": "x" * 6000}).status_code == 422
    assert client.post("/api/analyze", json={"text": "ok", "analyzers": ["astrology"]}).status_code == 422


def _wait(client, job_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(f"/api/batch/{job_id}").json()["status"]
        if status in ("completed", "failed"):
            return status
        time.sleep(0.1)
    raise TimeoutError


def test_batch_csv_upload_flow(client):
    csv = "date,comment,stars\n" + "\n".join(
        f"2026-09-{(i % 28) + 1:02d},{'I love it great app' if i % 2 else 'awful crash again'},{i % 5}" for i in range(30))
    files = {"file": ("reviews.csv", csv.encode(), "text/csv")}

    preview = client.post("/api/batch/preview", files=files).json()
    assert preview["rows"] == 30
    assert preview["suggested_text_column"] == "comment" and preview["suggested_date_column"] == "date"

    job = client.post("/api/batch/upload", files=files, data={"text_column": "comment", "date_column": "date"}).json()
    assert _wait(client, job["job_id"]) == "completed"
    res = client.get(f"/api/batch/{job['job_id']}/results").json()
    assert res["summary"]["counts"]["positive"] == 15 and len(res["rows"]) == 30
    assert res["summary"]["trend"]

    export = client.get(f"/api/batch/{job['job_id']}/export")
    assert export.status_code == 200 and export.text.startswith("text,sentiment")


def test_batch_texts_and_limits(client):
    job = client.post("/api/batch/texts", json={"texts": ["great", "awful", "meh"]}).json()
    assert _wait(client, job["job_id"]) == "completed"
    assert client.post("/api/batch/upload", files={"file": ("a.csv", b"x\n1", "text/csv")},
                       data={"text_column": "nope"}).status_code == 400


def test_sample_dataset_is_served(client):
    r = client.get("/api/batch/sample")
    assert r.status_code == 200 and r.text.startswith("review_date,platform,review_text")


def test_prometheus_metrics(client):
    client.get("/api/system/health")
    body = client.get("/metrics").text
    assert "sp_http_requests_total" in body
