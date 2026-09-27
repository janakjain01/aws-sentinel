"""MQTT data ingest for streaming AWS readings.

Feeds real-time JSON messages into StreamScreener and saves verdicts.
Requires paho-mqtt to be installed.
"""
import json
import logging
import os
import sqlite3
import time
from threading import Event

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

import db
from stream import StreamScreener

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MQTTIngester:
    def __init__(self, broker="localhost", port=1883, topic="aws/+/readings",
                 user=None, password=None, db_path="data/live.db", archive_path="data/aws.db"):
        if mqtt is None:
            raise ImportError("paho-mqtt is required for MQTT ingest (pip install paho-mqtt>=2.0)")

        self.broker = broker
        self.port = port
        self.topic = topic
        self.user = user
        self.password = password
        
        self.con = db.connect(db_path)
        db.init_live(self.con)
        
        # We need stations for StreamScreener
        self.archive_con = db.connect(archive_path)
        import pandas as pd
        self.stations = pd.read_sql_query("SELECT * FROM stations", self.archive_con)
        self.screener = StreamScreener(self.stations)
        
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sentinel_ingest")
        if self.user and self.password:
            self.client.username_pw_set(self.user, self.password)
            
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_disconnect = self.on_disconnect
        
        self.stop_event = Event()

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            logger.info(f"Connected to MQTT broker {self.broker}:{self.port}")
            self.client.subscribe(self.topic)
            logger.info(f"Subscribed to topic: {self.topic}")
        else:
            logger.error(f"Failed to connect, return code {reason_code}")

    def on_disconnect(self, client, userdata, flags, reason_code, properties):
        logger.warning(f"Disconnected from MQTT broker with code {reason_code}")

    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode('utf-8'))
            
            # Extract basic required fields
            station_id = payload.get("station_id")
            ts = payload.get("ts")
            if not station_id or not ts:
                logger.debug("Message missing station_id or ts, ignoring")
                return

            # Construct reading dict for StreamScreener
            reading = {
                "station_id": station_id,
                "ts": ts,
                "temp_c": payload.get("temp_c"),
                "rh_pct": payload.get("rh_pct"),
                "pressure_hpa": payload.get("pressure_hpa"),
                "dew_point_c": payload.get("dew_point_c"),
                "wind_speed_ms": payload.get("wind_speed_ms"),
                "wind_dir_deg": payload.get("wind_dir_deg"),
                "rain_mm": payload.get("rain_mm"),
                "battery_v": payload.get("battery_v"),
            }
            
            # Save raw reading to live_readings
            cols = ["station_id", "ts", "temp_c", "rh_pct", "dew_point_c", 
                    "pressure_hpa", "wind_speed_ms", "wind_dir_deg", "rain_mm", "battery_v"]
            vals = [reading.get(c) for c in cols]
            
            placeholders = ",".join(["?"] * len(cols))
            self.con.execute(
                f"INSERT OR IGNORE INTO live_readings ({','.join(cols)}) VALUES ({placeholders})",
                vals
            )
            
            # Screen reading
            verdict = self.screener.push(reading)
            
            # Store verdict
            v_cols = ["station_id", "ts", "status", "score", "reason", "rule_count", 
                      "flagged", "root_cause", "action", "rules"]
            v_vals = [verdict.get(c) for c in v_cols]
            # Convert bool to int for flagged, rules to string
            v_vals[v_cols.index("flagged")] = int(verdict.get("flagged", 0))
            v_vals[v_cols.index("rules")] = ",".join(verdict.get("rules", []))
            
            v_placeholders = ",".join(["?"] * len(v_cols))
            self.con.execute(
                f"INSERT OR REPLACE INTO verdicts ({','.join(v_cols)}) VALUES ({v_placeholders})",
                v_vals
            )
            self.con.commit()
            
        except json.JSONDecodeError:
            logger.debug(f"Invalid JSON payload on {msg.topic}")
        except Exception as e:
            logger.error(f"Error processing message: {e}")

    def start(self):
        logger.info("Starting MQTT ingester...")
        self.client.connect_async(self.broker, self.port, 60)
        self.client.loop_start()
        
        try:
            while not self.stop_event.is_set():
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Interrupted, stopping...")
        finally:
            self.stop()

    def stop(self):
        logger.info("Stopping MQTT ingester...")
        self.stop_event.set()
        self.client.loop_stop()
        self.client.disconnect()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MQTT Ingest for AWS Sentinel")
    parser.add_argument("--broker", default=os.environ.get("SENTINEL_MQTT_BROKER", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SENTINEL_MQTT_PORT", 1883)))
    parser.add_argument("--topic", default=os.environ.get("SENTINEL_MQTT_TOPIC", "aws/+/readings"))
    
    args = parser.parse_args()
    
    user = os.environ.get("SENTINEL_MQTT_USER")
    password = os.environ.get("SENTINEL_MQTT_PASS")
    
    db_path = os.path.join(os.path.dirname(__file__), "..", "data", "live.db")
    archive_path = os.path.join(os.path.dirname(__file__), "..", "data", "aws.db")
    
    ingester = MQTTIngester(
        broker=args.broker, port=args.port, topic=args.topic,
        user=user, password=password, db_path=db_path, archive_path=archive_path
    )
    ingester.start()
