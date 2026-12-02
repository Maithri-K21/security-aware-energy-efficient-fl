import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from paho.mqtt.client import Client
from security.rate_limiter import (
    REQUEST_LIMIT,
    check_rate_limit,
    reset_rate_limiter,
)
from security.temporary_device_block import TemporaryDeviceBlocklist


with patch.object(Client, "connect"), patch.object(Client, "loop_forever"):
    import mqtt_receiver


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TemporaryDeviceBlockTests(unittest.TestCase):
    def setUp(self):
        self.original_log = mqtt_receiver.EVENT_LOG
        self.original_blocks = mqtt_receiver.TEMPORARY_BLOCKS
        self.original_handler = mqtt_receiver.handle_request
        self.temp_dir = tempfile.TemporaryDirectory()
        mqtt_receiver.EVENT_LOG = Path(self.temp_dir.name) / "events.jsonl"
        self.clock = FakeClock()
        mqtt_receiver.TEMPORARY_BLOCKS = TemporaryDeviceBlocklist(
            clock=self.clock
        )
        reset_rate_limiter()

    def tearDown(self):
        mqtt_receiver.EVENT_LOG = self.original_log
        mqtt_receiver.TEMPORARY_BLOCKS = self.original_blocks
        mqtt_receiver.handle_request = self.original_handler
        reset_rate_limiter()
        self.temp_dir.cleanup()

    @staticmethod
    def message(data):
        return type(
            "Message",
            (),
            {"payload": json.dumps(data).encode("utf-8")},
        )()

    def send(self, data):
        mqtt_receiver.on_message(None, None, self.message(data))

    def events(self):
        return [
            json.loads(line)
            for line in mqtt_receiver.EVENT_LOG.read_text(
                encoding="utf-8"
            ).splitlines()
        ]

    def send_ddos(self, device_id):
        mqtt_receiver.handle_request = lambda record, source_id: {
            "status": "blocked",
            "prediction": 1,
            "reason": "Predicted DDoS traffic",
        }
        self.send({
            "device_id": device_id,
            "traffic_features": {"feature": 1.0},
            "dataset_label": 1,
            "demo_type": "temporary_block_test",
        })

    def test_ddos_prediction_blocks_device_and_logs_original_decision(self):
        self.send_ddos("device-a")

        self.assertTrue(mqtt_receiver.TEMPORARY_BLOCKS.is_blocked("device-a"))
        event = self.events()[0]
        self.assertEqual(event["status"], "blocked")
        self.assertEqual(event["prediction"], 1)
        self.assertEqual(event["reason"], "Predicted DDoS traffic")
        self.assertEqual(event["device_id"], "device-a")

    def test_blocked_traffic_message_skips_classifier_and_logs_same_schema(self):
        self.send_ddos("device-a")
        calls = []
        mqtt_receiver.handle_request = (
            lambda record, source_id: calls.append(source_id)
        )

        self.send({
            "device_id": "device-a",
            "traffic_features": {"feature": 1.0},
            "dataset_label": 0,
            "demo_type": "temporary_block_test",
        })

        self.assertEqual(calls, [])
        event = self.events()[-1]
        self.assertEqual(
            set(event),
            {
                "device_id",
                "fl_client_id",
                "status",
                "prediction",
                "reason",
                "actual_label",
                "demo_type",
            },
        )
        self.assertEqual(event["device_id"], "device-a")
        self.assertEqual(event["status"], "blocked")
        self.assertIsNone(event["prediction"])
        self.assertEqual(
            event["reason"],
            "Device temporarily blocked after DDoS detection",
        )

    def test_other_device_is_unaffected(self):
        self.send_ddos("device-a")
        handled = []
        mqtt_receiver.handle_request = lambda record, source_id: (
            handled.append(source_id)
            or {
                "status": "allowed",
                "prediction": 0,
                "reason": "Request classified as normal and within the rate limit",
            }
        )

        self.send({
            "device_id": "device-b",
            "traffic_features": {"feature": 1.0},
        })

        self.assertEqual(handled, ["device-b"])
        self.assertFalse(mqtt_receiver.TEMPORARY_BLOCKS.is_blocked("device-b"))

    def test_block_is_active_before_deadline_and_expires_at_deadline(self):
        self.send_ddos("device-a")
        self.clock.advance(59.999)
        self.assertTrue(mqtt_receiver.TEMPORARY_BLOCKS.is_blocked("device-a"))
        self.clock.advance(0.001)
        self.assertFalse(mqtt_receiver.TEMPORARY_BLOCKS.is_blocked("device-a"))

    def test_expired_device_is_classified_and_rate_limited_normally(self):
        for _ in range(REQUEST_LIMIT):
            self.assertTrue(check_rate_limit("device-a")["allowed"])

        with patch(
            "security.request_handler.predict_request",
            return_value={
                "status": "blocked",
                "prediction": 1,
                "reason": "Predicted DDoS traffic",
            },
        ):
            self.send({
                "device_id": "device-a",
                "traffic_features": {"feature": 1.0},
            })

        self.clock.advance(60.0)
        with patch(
            "security.request_handler.predict_request",
            return_value={
                "status": "allowed",
                "prediction": 0,
                "reason": "Predicted normal traffic",
            },
        ) as classifier:
            self.send({
                "device_id": "device-a",
                "traffic_features": {"feature": 1.0},
            })

        classifier.assert_called_once()
        self.assertEqual(self.events()[-1]["status"], "limited")
        self.assertFalse(mqtt_receiver.TEMPORARY_BLOCKS.is_blocked("device-a"))

    def test_new_ddos_after_expiry_starts_another_block(self):
        self.send_ddos("device-a")
        self.clock.advance(60.0)
        self.send_ddos("device-a")

        self.assertTrue(mqtt_receiver.TEMPORARY_BLOCKS.is_blocked("device-a"))
        self.clock.advance(59.999)
        self.assertTrue(mqtt_receiver.TEMPORARY_BLOCKS.is_blocked("device-a"))

    def test_block_check_also_rejects_temperature_messages(self):
        self.send_ddos("device-a")
        handler_calls = []
        mqtt_receiver.handle_request = (
            lambda record, source_id: handler_calls.append(source_id)
        )

        self.send({
            "device_id": "device-a",
            "temperature": 22.5,
            "status": "normal",
        })

        self.assertEqual(handler_calls, [])
        event = self.events()[-1]
        self.assertEqual(event["status"], "blocked")
        self.assertIsNone(event["prediction"])

    def test_ddos_does_not_add_a_request_to_rate_limiter(self):
        self.send_ddos("device-a")

        result = check_rate_limit("device-a")
        self.assertTrue(result["allowed"])
        self.assertEqual(result["remaining"], REQUEST_LIMIT - 1)


if __name__ == "__main__":
    unittest.main()
