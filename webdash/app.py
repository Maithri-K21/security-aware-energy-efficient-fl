
"""Flask dashboard for MQTT monitoring and live federated learning."""

import json
import csv
import subprocess
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
LOG_PATH = PROJECT_DIR / "mqtt_security_events.jsonl"
RUNS_DIR = PROJECT_DIR / "runs"

MAX_BYTES = 5 * 1024 * 1024
STATUSES = ("allowed", "blocked", "limited", "invalid")

app = Flask(__name__, static_folder=str(HERE / "static"))

fl_lock = threading.Lock()
current_run = None


def read_events():
    """Read MQTT events without modifying the log."""
    if not LOG_PATH.exists():
        return None

    size = LOG_PATH.stat().st_size

    with open(LOG_PATH, "rb") as f:
        if size > MAX_BYTES:
            f.seek(size - MAX_BYTES)
            f.readline()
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


def read_fl_events(log_path):
    """Read FL JSONL events, skipping incomplete lines."""
    if not log_path.exists():
        return []

    events = []

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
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
        return jsonify({
            "log_found": False,
            "counts": {},
            "devices": [],
            "latest": [],
        })

    counts = {s: 0 for s in STATUSES}
    devices = {}

    for e in events:
        status = e.get("status")

        if status in counts:
            counts[status] += 1

        name = e.get("device_id") or "unknown"
        d = devices.setdefault(
            name,
            {"device_id": name, "total": 0, **{s: 0 for s in STATUSES}},
        )

        d["total"] += 1

        if status in STATUSES:
            d[status] += 1

        d["last_status"] = status
        d["last_reason"] = e.get("reason")
        d["last_time"] = e.get("time")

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
        "devices": sorted(
            devices.values(),
            key=lambda d: d["device_id"],
        ),
        "latest": latest,
        "timeline": [e.get("status") for e in events[-40:]],
    })


@app.route("/api/fl/start", methods=["POST"])
def start_fl():
    global current_run

    data = request.get_json(silent=True) or {}

    mode = data.get("mode", "standard")
    if mode not in ("standard", "energy", "balanced"):
        return jsonify({"error": "Invalid selection mode."}), 400

    try:
        malicious_client = data.get("malicious_client")
        poison_rate = float(data.get("poison_rate", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid poisoning settings."}), 400

    if not 0 <= poison_rate <= 1:
        return jsonify({"error": "Poison rate must be between 0 and 1."}), 400

    if malicious_client is not None:
        try:
            malicious_client = int(malicious_client)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid malicious client."}), 400

        if not 1 <= malicious_client <= 5:
            return jsonify({"error": "Client must be between 1 and 5."}), 400

    if poison_rate > 0 and malicious_client is None:
        return jsonify({
            "error": "Choose a malicious client when poisoning is enabled."
        }), 400

    disable_defense = bool(data.get("disable_defense", False))

    with fl_lock:
        if current_run is not None:
            process = current_run["process"]

            if process.poll() is None:
                return jsonify({
                    "error": "An FL run is already in progress."
                }), 409

        run_id = (
            datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:6]
        )

        run_dir = RUNS_DIR / f"dashboard_{run_id}"
        log_name = "events.jsonl"

        command = [
            sys.executable,
            "federated_learning.py",
            "--selection", mode,
            "--run-dir", str(run_dir),
            "--live-log", log_name,
        ]

        if malicious_client is not None:
            command.extend([
                "--live-malicious-client",
                str(malicious_client),
            ])

        if poison_rate > 0:
            command.extend([
                "--live-poison-rate",
                str(poison_rate),
            ])

        if disable_defense:
            command.append("--disable-defense")

        try:
            process = subprocess.Popen(
                command,
                cwd=str(PROJECT_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            return jsonify({
                "error": f"Could not start FL process: {exc}"
            }), 500

        current_run = {
            "run_id": run_id,
            "mode": mode,
            "run_dir": run_dir,
            "log_path": run_dir / log_name,
            "process": process,
        }

    return jsonify({
        "started": True,
        "run_id": run_id,
        "mode": mode,
    }), 202


@app.route("/api/fl/status")
def fl_status():
    if current_run is None:
        return jsonify({
            "has_run": False,
            "running": False,
            "events": [],
        })

    process = current_run["process"]
    events = read_fl_events(current_run["log_path"])

    return jsonify({
        "has_run": True,
        "run_id": current_run["run_id"],
        "mode": current_run["mode"],
        "running": process.poll() is None,
        "return_code": process.poll(),
        "events": events,
    })
@app.route("/api/results")
def results():
    def read_csv_file(filename):
        path = PROJECT_DIR / filename

        if not path.exists():
            return []

        with open(path, "r", newline="", encoding="utf-8-sig") as file:
            return list(csv.DictReader(file))

    return jsonify({
        "selection": read_csv_file("selection_comparison_results.csv"),
        "poisoning": read_csv_file("poisoning_round_results.csv"),
        "multi_seed": read_csv_file("multi_seed_results.csv"),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
