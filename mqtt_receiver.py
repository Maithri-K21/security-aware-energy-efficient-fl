
import json
import paho.mqtt.client as mqtt
from pathlib import Path
from security.request_handler import handle_request

BROKER = "localhost"
PORT = 1883
TOPIC = "iot/+/telemetry"
EVENT_LOG = Path("mqtt_security_events.jsonl")


def on_connect(client, userdata, flags, reason_code, properties):
    print("Connected to MQTT broker!")
    client.subscribe(TOPIC)



def on_message(client, userdata, message):
    try:
        data = json.loads(message.payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        print("Rejected: malformed JSON message")
        return

    if not isinstance(data, dict):
        print("Rejected: message must be a JSON object")
        return

    device_id = data.get("device_id")
    if not isinstance(device_id, str) or not device_id.strip():
        print("Rejected: device_id is missing or invalid")
        return

    # Network traffic message: send 37 features to the existing model.
       
    if "traffic_features" in data:
        result = handle_request(
            record=data["traffic_features"],
            source_id=device_id,
        )

        event = {
            "device_id": device_id,
            "fl_client_id": data.get("fl_client_id"),
            "status": result["status"],
            "prediction": result["prediction"],
            "reason": result["reason"],
            "actual_label": data.get("dataset_label"),
            "demo_type": data.get("demo_type"),
        }

        with EVENT_LOG.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")

        print(f"\nTraffic received from {device_id}")
        print("Security decision:")
        print(result)
        print("Dashboard event saved.")
        return

    # Existing temperature sensor message validation.
    if "temperature" not in data:
        print("Rejected: temperature is missing")
        return

    temperature = data["temperature"]
    if isinstance(temperature, bool) or not isinstance(
        temperature, (int, float)
    ):
        print("Rejected: temperature must be a number")
        return

    if data.get("status") not in ("normal", "suspicious"):
        print("Rejected: invalid status")
        return

    print("\nIoT message received:")
    print(data)
    print("Telemetry validated. No DDoS prediction made.")


client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id="python_iot_receiver",
)

client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT, 60)
print("Waiting for sensor messages...")
client.loop_forever()
