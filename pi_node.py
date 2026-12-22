
import time
import json
import threading
import sqlite3
import io
import wave
import requests
from datetime import datetime

import numpy as np

import board
import busio
import RPi.GPIO as GPIO
import sounddevice as sd
import adafruit_bme680
import adafruit_ccs811

from flask import Flask, jsonify, request

# =====================================================================
# WIRING / PINS
# GPIO numbers below are BCM numbers (what RPi.GPIO uses).
# "physical" = the pin number printed on the 40-pin header.
# ---------------------------------------------------------------------
# INMP441 microphone (I2S - these three pins are fixed by the I2S
# peripheral and set by the overlay in /boot/firmware/config.txt,
# not by Python code)
#   L/R -> physical 14  (GND)          = left channel
#   WS  -> physical 35  (GPIO19)       = word select / LRCLK
#   SCK -> physical 12  (GPIO18)       = bit clock
#   SD  -> physical 38  (GPIO20)       = data in
# BME680   SDA -> physical 3 (GPIO2)   SCL -> physical 5 (GPIO3)
# CCS811   SDA -> physical 3 (GPIO2)   SCL -> physical 5 (GPIO3)
#          WAK -> physical 9 (GND)
# PIR      OUT -> physical 11 (GPIO17)
# Servo    SIG -> physical 32 (GPIO12, hardware PWM)
# Fan relay    -> physical 13 (GPIO27)
# LED          -> physical 16 (GPIO23)
# =====================================================================

I2S_BCLK_GPIO = 18
I2S_LRCLK_GPIO = 19
I2S_DIN_GPIO = 20

CONFIG = {
    "noise_threshold_db": 65.0,
    "temp_max": 26.0,
    "temp_min": 20.0,
    "co2_max": 1000,
    "co2_open_threshold": 500,
    "co2_normal_threshold": 500,
    "temp_cold_max": 18.0,
    "room_area_m2": 40.0,
    "inactivity_timeout": 300,

    "noise_measure_interval": 40,

    "noise_confirm_count": 2,

    "noise_repeat_interval": 180,

    "actuator_cooldown": 10,

    "audio_duration": 4.0,

    "audio_sample_rate": 16000,

    # ALSA device index of the I2S microphone. None = system default.
    # Run  python3 -c "import sounddevice; print(sounddevice.query_devices())"
    # on the Pi, then put the I2S mic card number here if the default is wrong.
    "audio_device": None
}

BACKEND_URL = "http://192.168.8.36:5000"   # IP of the machine running backend.py

AUDIO_UPLOAD_URL = (
    BACKEND_URL + "/api/library-telemetry"
)

MICROPHONE_ID = "RASPBERRY_PI_LIBRARY_MIC_01"

# How often the Pi reports its readings to the backend.
# Each post is a small JSON request with a short timeout, so a backend
# that is down can never stall the control loop for long.
ENVIRONMENT_INTERVAL = 30
OCCUPANCY_INTERVAL = 60
HEARTBEAT_INTERVAL = 60
TELEMETRY_TIMEOUT = 3


SYSTEM_STATE = {

    "temperature": 0.0,
    "co2": 400,

    "db": 40.0,
    "noise_status": "quiet",
    "noise_confirmations": 0,
    "noise_start_time": None,
    "last_alert_time": 0,

    "backend_connection": "Not tested",
    "last_audio_upload": None,
    "last_ai_classification": None,
    "last_ai_confidence": None,

    "occupied": False,
    "last_activity_time": time.time(),

    "window_open": False,
    "fan_on": False,
    "lights_on": False,

    "sensor_health": {
        "BME680": "OK",
        "CCS811": "OK",
        "INMP441": "OK"
    }
}



def init_db():
    conn = sqlite3.connect("library_data.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS noise_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            area_name TEXT DEFAULT 'LIBRARY',
            db_level REAL,
            timestamp TEXT,
            status TEXT DEFAULT 'جديد'
        )
    """)

    conn.commit()
    conn.close()


def log_alert_to_db(db_level, area_name="LIBRARY"):
    conn = sqlite3.connect("library_data.db")
    cursor = conn.cursor()

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute(
        """
        INSERT INTO noise_alerts
        (area_name, db_level, timestamp, status)
        VALUES (?, ?, ?, ?)
        """,
        (area_name, round(db_level, 1), now, "جديد")
    )

    conn.commit()
    conn.close()



PIN_PIR = 17            # physical 11 - PIR OUT
PIN_RELAY_FAN = 27      # physical 13 - fan relay (active LOW)
PIN_LIGHT_LED = 23      # physical 16 - LED (active LOW)
PIN_SERVO_WINDOW = 12   # physical 32 - servo signal (hardware PWM)

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

GPIO.setup(PIN_PIR, GPIO.IN)

GPIO.setup(
    PIN_RELAY_FAN,
    GPIO.OUT,
    initial=GPIO.HIGH
)

GPIO.setup(
    PIN_LIGHT_LED,
    GPIO.OUT,
    initial=GPIO.HIGH
)

GPIO.setup(PIN_SERVO_WINDOW, GPIO.OUT)

servo_pwm = GPIO.PWM(PIN_SERVO_WINDOW, 50)
servo_pwm.start(0)

i2c = busio.I2C(board.SCL, board.SDA)

try:
    bme680 = adafruit_bme680.Adafruit_BME680_I2C(
        i2c,
        address=0x77
    )

except Exception as e:
    bme680 = None
    SYSTEM_STATE["sensor_health"]["BME680"] = f"Error: {e}"

try:
    ccs811 = adafruit_ccs811.CCS811(
        i2c,
        address=0x5A
    )

except Exception as e:
    ccs811 = None
    SYSTEM_STATE["sensor_health"]["CCS811"] = f"Error: {e}"

last_window_action = 0


def set_window(open_state: bool):
    global last_window_action

    if SYSTEM_STATE["window_open"] == open_state:
        return

    if time.time() - last_window_action < CONFIG["actuator_cooldown"]:
        return

    duty = 7.5 if open_state else 2.5

    servo_pwm.ChangeDutyCycle(duty)
    time.sleep(0.5)
    servo_pwm.ChangeDutyCycle(0)

    SYSTEM_STATE["window_open"] = open_state
    last_window_action = time.time()

    print(
        f"[ACTUATOR] النافذة الآن: "
        f"{'مفتوحة' if open_state else 'مغلقة'}"
    )


def set_fan(state: bool):
    if SYSTEM_STATE["fan_on"] != state:

        GPIO.output(
            PIN_RELAY_FAN,
            GPIO.LOW if state else GPIO.HIGH
        )

        SYSTEM_STATE["fan_on"] = state

        print(
            f"[ACTUATOR] المروحة الآن: "
            f"{'تعمل' if state else 'متوقفة'}"
        )


def set_lights(state: bool):
    if SYSTEM_STATE["lights_on"] != state:

        GPIO.output(
            PIN_LIGHT_LED,
            GPIO.LOW if state else GPIO.HIGH
        )

        SYSTEM_STATE["lights_on"] = state

        print(
            f"[ACTUATOR] الإضاءة الإضافية الآن: "
            f"{'تعمل' if state else 'متوقفة'}"
        )

def record_audio():

    duration = CONFIG["audio_duration"]
    fs = CONFIG["audio_sample_rate"]

    recording = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype="float32",
        device=CONFIG.get("audio_device")
    )

    sd.wait()

    recording = np.asarray(
        recording,
        dtype=np.float32
    )

    rms = float(np.sqrt(np.mean(recording ** 2)))

    # تحويل تقريبي إلى dB
    if rms > 0:
        db = 20 * np.log10(rms) + 94.0
        db = max(30.0, min(110.0, float(db)))
    else:
        db = 35.0

    return recording, db


def convert_audio_to_wav(recording, fs):

    audio_int16 = np.clip(
        recording,
        -1.0,
        1.0
    )

    audio_int16 = (
        audio_int16 * 32767
    ).astype(np.int16)

    audio_bytes = io.BytesIO()

    with wave.open(audio_bytes, "wb") as wav_file:

        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(fs)

        wav_file.writeframes(
            audio_int16.tobytes()
        )

    audio_bytes.seek(0)

    return audio_bytes

def send_audio_to_backend(recording, current_db):

    fs = CONFIG["audio_sample_rate"]

    wav_file = convert_audio_to_wav(
        recording,
        fs
    )

    try:

        print("[BACKEND] Sending audio recording...")

        response = requests.post(
            AUDIO_UPLOAD_URL,

            files={
                "audio": (
                    "library_audio.wav",
                    wav_file,
                    "audio/wav"
                )
            },

            data={
                "microphone_id": MICROPHONE_ID,
                "duration_seconds": CONFIG["audio_duration"]
            },

            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        SYSTEM_STATE["backend_connection"] = "Connected"

        SYSTEM_STATE["last_audio_upload"] = (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        classification = result.get("classification")

        SYSTEM_STATE["last_ai_classification"] = classification

        SYSTEM_STATE["last_ai_confidence"] = result.get(
            "confidence"
        )

        print("[BACKEND] Audio sent successfully.")

        print(
            f"[AI] Classification: {classification}"
        )

        print(
            f"[AI] Confidence: "
            f"{result.get('confidence')}"
        )

        print(
            f"[AUDIO] dB: {current_db:.1f}"
        )


        if str(classification).lower() == "noise":

            SYSTEM_STATE["noise_confirmations"] += 1

            SYSTEM_STATE["noise_status"] = "confirming"

            print(
                "[NOISE] Noise detected. "
                "Waiting for the next reading."
            )

        elif str(classification).lower() == "normal":

            SYSTEM_STATE["noise_confirmations"] = 0

            SYSTEM_STATE["noise_status"] = "quiet"

            SYSTEM_STATE["noise_start_time"] = None

            print("[NOISE] Normal sound detected.")

        return result

    except requests.exceptions.RequestException as e:

        SYSTEM_STATE["backend_connection"] = "Disconnected"

        print(
            f"[BACKEND ERROR] Could not send audio: {e}"
        )

        return None

    except Exception as e:

        print(
            f"[AUDIO ERROR] Upload processing failed: {e}"
        )

        return None

    finally:

        wav_file.close()


def post_json(path: str, payload: dict):

    # Never raises: a failed post must not stop the control loop.
    try:

        response = requests.post(
            BACKEND_URL + path,
            json=payload,
            timeout=TELEMETRY_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException as e:

        print(
            f"[BACKEND ERROR] {path}: {e}"
        )

        return None

    except Exception as e:

        print(
            f"[BACKEND ERROR] {path}: {e}"
        )

        return None


def send_environment_reading():

    payload = {
        "temperature": (
            SYSTEM_STATE["temperature"]
            if bme680
            else None
        ),
        "co2": (
            SYSTEM_STATE["co2"]
            if ccs811
            else None
        ),
        "data_source": "real"
    }

    if (
        payload["temperature"] is None
        and payload["co2"] is None
    ):

        return

    if post_json("/api/environment", payload):

        print(
            f"[BACKEND] Environment sent: "
            f"{payload['temperature']} C, "
            f"{payload['co2']} ppm"
        )


def send_occupancy_reading():

    payload = {
        "occupied": bool(SYSTEM_STATE["occupied"]),
        "data_source": "real"
    }

    if post_json("/api/occupancy", payload):

        print(
            f"[BACKEND] Occupancy sent: {payload['occupied']}"
        )


def send_microphone_heartbeat():

    payload = {
        "microphone_id": MICROPHONE_ID,
        "online": True,
        "note": "Raspberry Pi I2S microphone"
    }

    if post_json("/api/microphones/heartbeat", payload):

        print("[BACKEND] Microphone heartbeat sent.")


last_noise_measure_time = time.time()

last_environment_post = 0

last_occupancy_post = 0

last_occupancy_state = None

last_heartbeat_post = 0


def control_loop():

    global last_noise_measure_time

    global last_environment_post
    global last_occupancy_post
    global last_occupancy_state
    global last_heartbeat_post

    while True:

        try:

            current_time = time.time()


            if bme680:

                SYSTEM_STATE["temperature"] = round(
                    bme680.temperature,
                    1
                )

            if ccs811 and ccs811.data_ready:

                SYSTEM_STATE["co2"] = ccs811.eco2

            if (
                current_time - last_environment_post
                >= ENVIRONMENT_INTERVAL
            ):

                last_environment_post = current_time

                send_environment_reading()


            if (
                current_time - last_noise_measure_time
                >= CONFIG["noise_measure_interval"]
            ):

                last_noise_measure_time = current_time

                try:

                    print(
                        "[AUDIO] Starting 4-second recording..."
                    )

                    recording, current_db = record_audio()

                    SYSTEM_STATE["db"] = round(
                        current_db,
                        1
                    )

                    SYSTEM_STATE["sensor_health"]["INMP441"] = "OK"

                    print(
                        f"[AUDIO] Recording completed. "
                        f"Sound level: {current_db:.1f} dB"
                    )

                    send_audio_to_backend(
                        recording,
                        current_db
                    )


                except Exception as audio_error:

                    SYSTEM_STATE["sensor_health"]["INMP441"] = (
                        f"Error: {audio_error}"
                    )

                    print(
                        f"[AUDIO ERROR] {audio_error}"
                    )


            pir_detected = (
                GPIO.input(PIN_PIR) == GPIO.HIGH
            )

            sound_activity = (
                SYSTEM_STATE["db"] > 48.0
            )

            if pir_detected or sound_activity:

                SYSTEM_STATE["last_activity_time"] = current_time

                SYSTEM_STATE["occupied"] = True

            else:

                if (
                    current_time -
                    SYSTEM_STATE["last_activity_time"]
                ) > CONFIG["inactivity_timeout"]:

                    SYSTEM_STATE["occupied"] = False

            if (
                SYSTEM_STATE["occupied"] != last_occupancy_state
                or current_time - last_occupancy_post
                >= OCCUPANCY_INTERVAL
            ):

                last_occupancy_state = SYSTEM_STATE["occupied"]

                last_occupancy_post = current_time

                send_occupancy_reading()

            if (
                current_time - last_heartbeat_post
                >= HEARTBEAT_INTERVAL
            ):

                last_heartbeat_post = current_time

                send_microphone_heartbeat()


            temp = SYSTEM_STATE["temperature"]

            co2 = SYSTEM_STATE["co2"]

            occupied = SYSTEM_STATE["occupied"]



            if co2 > CONFIG["co2_max"]:

                set_window(True)

            else:

                if not occupied:

                    set_window(False)

                elif temp > CONFIG["temp_max"]:

                    set_window(True)

                elif temp < CONFIG["temp_min"]:

                    set_window(False)

            if not occupied:

                set_lights(False)

                set_fan(False)

            else:


                if (
                    temp > CONFIG["temp_max"]
                    or co2 > CONFIG["co2_max"]
                ):

                    set_fan(True)

                elif temp <= (
                    CONFIG["temp_max"] - 1.5
                ):

                    set_fan(False)


                # the LED follows occupancy
                set_lights(True)


        except Exception as e:

            print(
                f"[ERROR] خطأ في حلقة التحكم: {e}"
            )

        time.sleep(1)

app = Flask(__name__)


@app.route("/api/status", methods=["GET"])
def get_status():

    return jsonify({
        "state": SYSTEM_STATE,
        "config": CONFIG
    })


@app.route("/api/config", methods=["POST"])
def update_config():

    data = request.json or {}

    for key in CONFIG:

        if key in data:

            if isinstance(CONFIG[key], float):

                CONFIG[key] = float(data[key])

            elif isinstance(CONFIG[key], int):

                CONFIG[key] = int(data[key])

            else:

                CONFIG[key] = data[key]

    return jsonify({
        "message": "تم تحديث الإعدادات بنجاح",
        "config": CONFIG
    })


@app.route("/api/alerts", methods=["GET"])
def get_alerts():

    conn = sqlite3.connect("library_data.db")

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM noise_alerts ORDER BY id DESC LIMIT 100"
    )

    rows = [
        dict(row)
        for row in cursor.fetchall()
    ]

    conn.close()

    return jsonify(rows)


@app.route("/api/alerts/<int:alert_id>", methods=["PATCH"])
def update_alert_status(alert_id):

    data = request.json or {}

    new_status = data.get(
        "status",
        "تم التنبيه"
    )

    conn = sqlite3.connect("library_data.db")

    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE noise_alerts
        SET status = ?
        WHERE id = ?
        """,
        (new_status, alert_id)
    )

    conn.commit()

    conn.close()

    return jsonify({
        "message": "تم تحديث حالة الإنذار"
    })


if __name__ == "__main__":

    try:

        init_db()

        print("=" * 50)
        print("LIBRASENSE - RASPBERRY PI")
        print("=" * 50)

        print(
            f"Backend URL: {BACKEND_URL}"
        )

        print(
            f"Audio interval: "
            f"{CONFIG['noise_measure_interval']} seconds"
        )

        print(
            f"Audio duration: "
            f"{CONFIG['audio_duration']} seconds"
        )

        print(
            "AI classification: Backend"
        )

        print(
            "Noise confirmation: 2 consecutive readings"
        )

        print(
            "First report: After confirmation by Backend"
        )

        print("=" * 50)


        hw_thread = threading.Thread(
            target=control_loop,
            daemon=True
        )

        hw_thread.start()

        # The Pi's own small Flask app. Port 5001, because backend.py uses 5000
        # on this same machine. Nothing in the dashboard calls this one.
        app.run(
            host="0.0.0.0",
            port=5001,
            debug=False,
            use_reloader=False
        )

    except KeyboardInterrupt:

        print(
            "\nجاري إيقاف النظام بأمان..."
        )

    finally:

        servo_pwm.stop()

        GPIO.cleanup()
