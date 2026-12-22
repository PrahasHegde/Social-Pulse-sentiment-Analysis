"""Observability: Prometheus metrics plus a small in-process latency window.

``/metrics`` exposes the standard Prometheus text format for scraping by
Prometheus or Grafana. ``/api/system/metrics`` serves a JSON digest
(p50/p95/p99 over the last 500 requests) for the dashboard.
"""
from __future__ import annotations

import time
from collections import Counter, deque

import numpy as np
from prometheus_client import Counter as PCounter
from prometheus_client import Histogram

REQUESTS = PCounter("sp_http_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram("sp_http_request_seconds", "HTTP request latency", ["route"],
                    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30))
PREDICTIONS = PCounter("sp_predictions_total", "Sentiment predictions", ["label", "source"])

_window: deque[tuple[float, str, float]] = deque(maxlen=500)  # (timestamp, route, seconds)
_labels: Counter[str] = Counter()
STARTED = time.time()


def observe_request(method: str, route: str, status: int, seconds: float) -> None:
    REQUESTS.labels(method, route, str(status)).inc()
    LATENCY.labels(route).observe(seconds)
    if route.startswith("/api/") and not route.startswith("/api/system"):
        _window.append((time.time(), route, seconds))


def observe_prediction(label: str, source: str, n: int = 1) -> None:
    PREDICTIONS.labels(label, source).inc(n)
    _labels[label] += n


def digest() -> dict:
    by_route: dict[str, list[float]] = {}
    for _, route, sec in _window:
        by_route.setdefault(route, []).append(sec * 1000)
    routes = []
    for route, vals in sorted(by_route.items()):
        a = np.array(vals)
        routes.append({"route": route, "count": len(a), "p50": round(float(np.percentile(a, 50)), 1),
                       "p95": round(float(np.percentile(a, 95)), 1), "p99": round(float(np.percentile(a, 99)), 1)})
    recent = [{"t": round(t, 1), "route": r, "ms": round(s * 1000, 1)} for t, r, s in list(_window)[-100:]]
    return {"uptime_s": round(time.time() - STARTED), "predictions": dict(_labels), "routes": routes, "recent": recent}
