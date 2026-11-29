
import json
import paho.mqtt.client as mqtt

BROKER = "localhost"
PORT = 1883
TOPIC = "iot/sensor_01/telemetry"


def on_connect(client, userdata, flags, reason_code, properties):
    print("Connected to MQTT broker!")
    client.subscribe(TOPIC)


def on_message(client, userdata, message):
    data = json.loads(message.payload.decode())
    if "device_id" not in data:
        print("Rejected: device_id is missing")
        return
    if "temperature" not in data:
        print("Rejected: temperature is missing")
        return

    if not isinstance(data["temperature"], (int, float)):
        print("Rejected: temperature must be a number")
        return
    if "status" not in data:
        print("Rejected: status is missing")
        return

    if data["status"] not in ("normal", "suspicious"):
        print("Rejected: invalid status")
        return
    print("\nIoT message received:")
    print(data)


client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id="python_iot_receiver"
)

client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT, 60)
print("Waiting for sensor messages...")
client.loop_forever()
