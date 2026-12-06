"""webdash - Step 0.

Serves the dashboard page and reads mqtt_security_events.jsonl (read-only).
Nothing here writes to the log or changes the receiver, security code or FL code.

Run from the project folder:   python webdash/app.py
Then open:                     http://127.0.0.1:5000
"""
import json
from pathlib import Path

from flask import Flask, jsonify, send_from_directory

HERE = Path(__file__).resolve().parent
LOG_PATH = HERE.parent / "mqtt_security_events.jsonl"   # project folder, next to webdash/
MAX_BYTES = 5 * 1024 * 1024                              # only read the last 5 MB of a big log
STATUSES = ("allowed", "blocked", "limited", "invalid")

app = Flask(__name__, static_folder=str(HERE / "static"))


def read_events():
    """Return the logged events (oldest first). Bad or half-written lines are skipped."""
    if not LOG_PATH.exists():
        return None
    size = LOG_PATH.stat().st_size
    with open(LOG_PATH, "rb") as f:
        if size > MAX_BYTES:
            f.seek(size - MAX_BYTES)
            f.readline()                                 # drop the partial first line
        raw = f.read()
    events = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/live")
def live():
    events = read_events()
    if events is None:
        return jsonify({"log_found": False, "counts": {}, "devices": [], "latest": []})

    counts = {s: 0 for s in STATUSES}
    devices = {}
    for e in events:
        status = e.get("status")
        if status in counts:
            counts[status] += 1
        name = e.get("device_id") or "unknown"
        d = devices.setdefault(name, {"device_id": name, "total": 0, **{s: 0 for s in STATUSES}})
        d["total"] += 1
        if status in STATUSES:
            d[status] += 1
        d["last_status"] = status
        d["last_reason"] = e.get("reason")
        d["last_time"] = e.get("time")       # stays empty until the receiver logs a time field

    latest = [
        {
            "time": e.get("time"),
            "device_id": e.get("device_id"),
            "status": e.get("status"),
            "reason": e.get("reason"),
            "demo_type": e.get("demo_type"),
        }
        for e in reversed(events[-10:])
    ]
    return jsonify({
        "log_found": True,
        "total": len(events),
        "counts": counts,
        "devices": sorted(devices.values(), key=lambda d: d["device_id"]),
        "latest": latest,
        "timeline": [e.get("status") for e in events[-40:]],
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
