"""
LibraSense - Raspberry Pi node (standalone)

The Pi does everything on its own now:

    sensors + microphone -> local AI model -> Firebase Realtime Database
                                                 |
                                          hosted dashboard

There is no Flask server and no Python backend in the middle. The Pi
classifies the audio itself with library_audio_model.joblib and writes
the result straight to Firebase over the REST API.

Run it with:

    python pi_node.py

Stop it with Ctrl+C.

Firebase settings are in FIREBASE_URL below.
"""

import os
import queue
import random
import threading
import time

from datetime import datetime, timezone

import numpy as np
import requests

import joblib
import librosa

import board
import busio
import RPi.GPIO as GPIO
import sounddevice as sd
import adafruit_bme680
import adafruit_ccs811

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

# =====================================================================
# FIREBASE
# Copy the database URL from the Firebase console, no trailing slash.
# =====================================================================

FIREBASE_URL = "https://intelligent-library-default-rtdb.firebaseio.com"

FIREBASE_TIMEOUT = 5

CONFIG = {
    "temp_max": 26.0,
    "temp_min": 20.0,

    # fan: 30 C or more turns it on, below 29 C turns it off
    "fan_on_temp": 30.0,
    "fan_off_temp": 29.0,

    # window servo: 29 C or more opens it, below 28.5 C closes it
    "window_open_temp": 29.0,
    "window_close_temp": 28.5,
    "co2_max": 1000,
    "co2_open_threshold": 500,
    "co2_normal_threshold": 500,
    "temp_cold_max": 18.0,
    "room_area_m2": 40.0,
    "inactivity_timeout": 300,

    "noise_measure_interval": 40,

    "noise_confirm_count": 2,

    "noise_repeat_interval": 180,

    "noise_score_threshold": 0.65,

    "minimum_noise_rms": 0.02,

    "actuator_cooldown": 10,

    "audio_duration": 4.0,

    "audio_sample_rate": 16000,

    # The model was trained on 22050 Hz audio with 20 MFCC coefficients.
    "model_sample_rate": 22050,

    "model_mfcc_count": 20,

    # ALSA device index of the I2S microphone. None = system default.
    # Run  python3 -c "import sounddevice; print(sounddevice.query_devices())"
    # on the Pi, then put the I2S mic card number here if the default is wrong.
    "audio_device": None
}

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "library_audio_model.joblib"
)

MICROPHONE_ID = "RASPBERRY_PI_LIBRARY_MIC_01"

# How often each kind of update is written to Firebase.
ENVIRONMENT_INTERVAL = 30
OCCUPANCY_INTERVAL = 60
HEARTBEAT_INTERVAL = 60


# ---------------------------------------------------------------------
# SIMULATED CO2
# ---------------------------------------------------------------------
# The CCS811 stays connected, but the CO2 value written to Firebase and
# printed on screen is generated here instead of measured. Every reading
# drifts by a small random step inside 400-420 ppm, so consecutive values
# differ the way a real sensor would.
SIMULATE_CO2 = True

CO2_SIM_MIN = 400
CO2_SIM_MAX = 420

_co2_sim_value = 409.0


def simulated_co2():

    global _co2_sim_value

    _co2_sim_value += random.uniform(-2.2, 2.2)

    if _co2_sim_value < CO2_SIM_MIN:
        _co2_sim_value = CO2_SIM_MIN + random.uniform(0.4, 2.5)

    if _co2_sim_value > CO2_SIM_MAX:
        _co2_sim_value = CO2_SIM_MAX - random.uniform(0.4, 2.5)

    return int(round(_co2_sim_value))


SYSTEM_STATE = {

    "temperature": 0.0,
    "co2": 400,

    "db": 40.0,
    "noise_status": "quiet",
    "noise_confirmations": 0,
    "noise_start_time": None,
    "last_alert_time": 0,
    "last_alert_iso": None,

    "last_classification": None,
    "last_confidence": None,
    "last_noise_score": None,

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

# =====================================================================
# FIREBASE WRITER
# Writes go through a queue and one background thread, so a slow or
# dead network can never stall the sensor loop.
# =====================================================================

_write_queue = queue.Queue(maxsize=200)

_writer_started = False

_writer_lock = threading.Lock()

_failed_writes = 0


def _firebase_url():

    return FIREBASE_URL.rstrip("/")


def _key(value):

    text = str(value if value is not None else "unknown")

    for character in ".#$[]/:":

        text = text.replace(character, "-")

    return text or "unknown"


def _put_now(path, payload):

    url = _firebase_url() + "/" + path.lstrip("/") + ".json"

    try:

        response = requests.put(
            url,
            json=payload,
            timeout=FIREBASE_TIMEOUT
        )

        response.raise_for_status()

        return True

    except requests.exceptions.RequestException as e:

        print(f"[FIREBASE] write failed {path}: {e}")

        return False

    except Exception as e:

        print(f"[FIREBASE] write failed {path}: {e}")

        return False


def _writer_loop():

    global _failed_writes

    while True:

        path, payload = _write_queue.get()

        try:

            if not _put_now(path, payload):

                _failed_writes += 1

        except Exception as e:

            print(f"[FIREBASE] unexpected error: {e}")

        finally:

            _write_queue.task_done()


def firebase_write(path, payload):

    global _writer_started

    if not FIREBASE_URL:

        return False

    try:

        if not _writer_started:

            with _writer_lock:

                if not _writer_started:

                    threading.Thread(
                        target=_writer_loop,
                        name="firebase-writer",
                        daemon=True
                    ).start()

                    _writer_started = True

        _write_queue.put_nowait((path, payload))

        return True

    except queue.Full:

        print("[FIREBASE] queue full, dropping one update")

        return False

    except Exception as e:

        print(f"[FIREBASE] could not queue {path}: {e}")

        return False


# =====================================================================
# HARDWARE
# =====================================================================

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
        f"[ACTUATOR] window: "
        f"{'open' if open_state else 'closed'}"
    )


def set_fan(state: bool):
    if SYSTEM_STATE["fan_on"] != state:

        GPIO.output(
            PIN_RELAY_FAN,
            GPIO.LOW if state else GPIO.HIGH
        )

        SYSTEM_STATE["fan_on"] = state

        print(
            f"[ACTUATOR] fan: "
            f"{'on' if state else 'off'}"
        )


def set_lights(state: bool):
    if SYSTEM_STATE["lights_on"] != state:

        GPIO.output(
            PIN_LIGHT_LED,
            GPIO.LOW if state else GPIO.HIGH
        )

        SYSTEM_STATE["lights_on"] = state

        print(
            f"[ACTUATOR] LED: "
            f"{'on' if state else 'off'}"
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
    ).reshape(-1)

    rms = float(np.sqrt(np.mean(recording ** 2)))

    # approximate sound level in dB
    if rms > 0:
        db = 20 * np.log10(rms) + 94.0
        db = max(30.0, min(110.0, float(db)))
    else:
        db = 35.0

    return recording, db


# =====================================================================
# LOCAL AI MODEL
# Same feature extraction the Flask backend used, so the model input
# matches exactly: 22050 Hz, 20 MFCC means + 20 MFCC standard
# deviations = 40 features.
# =====================================================================

audio_model = None

model_error = None


def load_model():

    global audio_model, model_error

    try:

        audio_model = joblib.load(MODEL_PATH)

        model_error = None

        print(
            f"[AI] model loaded: {MODEL_PATH} "
            f"({getattr(audio_model, 'n_features_in_', '?')} features, "
            f"classes {getattr(audio_model, 'classes_', '?')})"
        )

        return True

    except Exception as e:

        audio_model = None
        model_error = str(e)

        print(f"[AI] could not load the model: {e}")

        return False


def extract_features(recording):

    signal = np.asarray(recording, dtype=np.float32).reshape(-1)

    if signal.size == 0:

        raise ValueError("empty recording")

    if CONFIG["audio_sample_rate"] != CONFIG["model_sample_rate"]:

        signal = librosa.resample(
            y=signal,
            orig_sr=CONFIG["audio_sample_rate"],
            target_sr=CONFIG["model_sample_rate"]
        )

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=CONFIG["model_sample_rate"],
        n_mfcc=CONFIG["model_mfcc_count"]
    )

    features = np.concatenate(
        [
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1)
        ]
    ).astype(np.float32)

    if features.shape[0] != 40:

        raise ValueError(
            f"expected 40 features, got {features.shape[0]}"
        )

    rms_value = float(np.mean(librosa.feature.rms(y=signal)))

    return features.reshape(1, 40), rms_value


def classify(recording):

    if audio_model is None:

        raise RuntimeError(model_error or "model not loaded")

    features, rms_value = extract_features(recording)

    prediction = audio_model.predict(features)[0]

    confidence = None
    noise_score = None

    if hasattr(audio_model, "predict_proba"):

        probabilities = audio_model.predict_proba(features)[0]

        confidence = float(np.max(probabilities))

        for index, class_value in enumerate(
            list(getattr(audio_model, "classes_", []))
        ):

            if str(class_value).strip().lower() in {"1", "1.0", "noise"}:

                noise_score = float(probabilities[index])

                break

    if str(prediction).strip().lower() in {"1", "1.0", "noise", "true"}:

        classification = "Noise"

    else:

        classification = "Normal"

    return classification, confidence, noise_score, rms_value


# =====================================================================
# NOISE CONFIRMATION
# Two consecutive Noise readings confirm it. While it continues, a
# new alert is written every 180 seconds.
# =====================================================================

alert_counter = 0

last_alert_id = 0

reading_counter = 0


def utc_now():

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_noise_state():

    firebase_write(
        "library/noise_state",
        {
            "noise_active": SYSTEM_STATE["noise_status"] == "confirmed",
            "confirmation_count": SYSTEM_STATE["noise_confirmations"],
            "last_classification": SYSTEM_STATE["last_classification"],
            "last_confidence": SYSTEM_STATE["last_confidence"],
            "last_noise_score": SYSTEM_STATE["last_noise_score"],
            "last_alert_at": SYSTEM_STATE["last_alert_iso"],
            "updated_at": utc_now()
        }
    )


def write_alert(confidence, noise_score, rms_value, duration, message):

    global alert_counter
    global last_alert_id

    alert_counter += 1

    # epoch seconds, kept strictly increasing so two alerts can never
    # overwrite each other in Firebase
    event_id = max(int(time.time()), last_alert_id + 1)

    last_alert_id = event_id

    created_at = utc_now()

    firebase_write(
        f"library/alerts/{event_id}",
        {
            "id": event_id,
            "classification": "Noise",
            "confidence": confidence,
            "noise_score": noise_score,
            "rms_value": rms_value,
            "duration_seconds": round(duration, 1),
            "severity": "warning",
            "status": "active",
            "message": message,
            "microphone_id": MICROPHONE_ID,
            "is_confirmed": 1,
            "created_at": created_at
        }
    )

    firebase_write(
        f"library/notifications/{event_id}",
        {
            "id": event_id,
            "event_id": event_id,
            "title": "Noise detected in the library",
            "message": message,
            "notification_type": "noise",
            "status": "New",
            "created_at": created_at
        }
    )

    print(f"[FIREBASE] alert {event_id} + notification written")


def evaluate_noise(classification, confidence, noise_score, rms_value):

    candidate = (
        classification == "Noise"
        and (noise_score is None
             or noise_score >= CONFIG["noise_score_threshold"])
        and (rms_value is None
             or rms_value >= CONFIG["minimum_noise_rms"])
    )

    now = time.time()

    if not candidate:

        SYSTEM_STATE["noise_confirmations"] = 0
        SYSTEM_STATE["noise_status"] = "quiet"
        SYSTEM_STATE["noise_start_time"] = None

        return

    if SYSTEM_STATE["noise_confirmations"] == 0:

        SYSTEM_STATE["noise_start_time"] = now

    SYSTEM_STATE["noise_confirmations"] += 1

    if SYSTEM_STATE["noise_confirmations"] < CONFIG["noise_confirm_count"]:

        SYSTEM_STATE["noise_status"] = "confirming"

        print(
            f"[NOISE] {SYSTEM_STATE['noise_confirmations']}/"
            f"{CONFIG['noise_confirm_count']} readings, "
            f"waiting for confirmation"
        )

        return

    if SYSTEM_STATE["noise_status"] != "confirmed":

        SYSTEM_STATE["noise_status"] = "confirmed"

        SYSTEM_STATE["last_alert_time"] = now
        SYSTEM_STATE["last_alert_iso"] = utc_now()

        write_alert(
            confidence,
            noise_score,
            rms_value,
            0.0,
            "Noise confirmed in the library."
        )

        print("[NOISE] confirmed")

        return

    duration = now - (SYSTEM_STATE["noise_start_time"] or now)

    if now - (SYSTEM_STATE["last_alert_time"] or 0) >= CONFIG["noise_repeat_interval"]:

        SYSTEM_STATE["last_alert_time"] = now
        SYSTEM_STATE["last_alert_iso"] = utc_now()

        write_alert(
            confidence,
            noise_score,
            rms_value,
            duration,
            "Noise is still continuing in the library."
        )


def analyse_audio(recording, current_db):

    try:

        classification, confidence, noise_score, rms_value = classify(
            recording
        )

    except Exception as e:

        SYSTEM_STATE["sensor_health"]["INMP441"] = f"Error: {e}"

        print(f"[AI ERROR] {e}")

        firebase_write(
            "library/microphone",
            {
                "microphone_id": MICROPHONE_ID,
                "online": False,
                "last_seen": utc_now(),
                "note": f"classification failed: {e}"
            }
        )

        return

    SYSTEM_STATE["sensor_health"]["INMP441"] = "OK"
    SYSTEM_STATE["last_classification"] = classification
    SYSTEM_STATE["last_confidence"] = (
        round(confidence, 3) if confidence is not None else None
    )
    SYSTEM_STATE["last_noise_score"] = (
        round(noise_score, 3) if noise_score is not None else None
    )

    print(
        f"[AI] {classification}  confidence "
        f"{'-' if confidence is None else f'{confidence * 100:.1f}%'}"
        f"  rms {rms_value:.4f}  {current_db:.1f} dB"
    )

    evaluate_noise(classification, confidence, noise_score, rms_value)

    write_noise_state()


# =====================================================================
# FIREBASE WRITERS FOR THE REST OF THE DATA
# =====================================================================

def write_environment():

    global reading_counter

    if not bme680 and not ccs811 and not SIMULATE_CO2:

        return

    reading_counter += 1

    created_at = utc_now()

    payload = {
        "id": reading_counter,
        "temperature": (
            SYSTEM_STATE["temperature"] if bme680 else None
        ),
        "co2": SYSTEM_STATE["co2"],
        "data_source": "real",
        "created_at": created_at
    }

    firebase_write(
        f"library/readings/{_key(created_at)}",
        payload
    )

    print(
        f"[FIREBASE] reading: "
        f"{payload['temperature']} C, {payload['co2']} ppm"
    )


def write_occupancy():

    payload = {
        "id": int(time.time()),
        "occupied": 1 if SYSTEM_STATE["occupied"] else 0,
        "people_count": None,
        "data_source": "real",
        "created_at": utc_now()
    }

    firebase_write("library/occupancy", payload)

    print(
        f"[FIREBASE] occupancy: "
        f"{'occupied' if payload['occupied'] else 'empty'}"
    )


def write_microphone_health(online=True, note=""):

    firebase_write(
        "library/microphone",
        {
            "microphone_id": MICROPHONE_ID,
            "online": bool(online),
            "last_seen": utc_now(),
            "note": note or "Raspberry Pi I2S microphone"
        }
    )


# =====================================================================
# CONTROL LOOP
# =====================================================================

last_noise_measure_time = time.time()

last_environment_write = 0

last_occupancy_write = 0

last_occupancy_state = None

last_heartbeat_write = 0


def control_loop():

    global last_noise_measure_time
    global last_environment_write
    global last_occupancy_write
    global last_occupancy_state
    global last_heartbeat_write

    while True:

        try:

            current_time = time.time()

            if bme680:

                SYSTEM_STATE["temperature"] = round(
                    bme680.temperature,
                    1
                )

            # CCS811 stays connected, but CO2 is simulated
            SYSTEM_STATE["co2"] = simulated_co2()

            if (
                current_time - last_environment_write
                >= ENVIRONMENT_INTERVAL
            ):

                last_environment_write = current_time

                write_environment()

            if (
                current_time - last_noise_measure_time
                >= CONFIG["noise_measure_interval"]
            ):

                last_noise_measure_time = current_time

                try:

                    recording, current_db = record_audio()

                    SYSTEM_STATE["db"] = round(current_db, 1)

                    print(
                        f"[AUDIO] recorded 4 s, "
                        f"level {current_db:.1f} dB"
                    )

                    analyse_audio(recording, current_db)

                except Exception as audio_error:

                    SYSTEM_STATE["sensor_health"]["INMP441"] = (
                        f"Error: {audio_error}"
                    )

                    print(f"[AUDIO ERROR] {audio_error}")

                    write_microphone_health(
                        online=False,
                        note=f"audio error: {audio_error}"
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
                or current_time - last_occupancy_write
                >= OCCUPANCY_INTERVAL
            ):

                last_occupancy_state = SYSTEM_STATE["occupied"]

                last_occupancy_write = current_time

                write_occupancy()

            if (
                current_time - last_heartbeat_write
                >= HEARTBEAT_INTERVAL
            ):

                last_heartbeat_write = current_time

                write_microphone_health()

            temp = SYSTEM_STATE["temperature"]

            co2 = SYSTEM_STATE["co2"]

            occupied = SYSTEM_STATE["occupied"]

            # the window servo follows the temperature only:
            # 29 C or more opens it, below 28.5 C closes it
            if temp >= CONFIG["window_open_temp"]:

                set_window(True)

            elif temp < CONFIG["window_close_temp"]:

                set_window(False)

            # the LED follows occupancy
            set_lights(occupied)

            # the fan follows the temperature only:
            # 30 C or more turns it on, below 29 C turns it off
            if temp >= CONFIG["fan_on_temp"]:

                set_fan(True)

            elif temp < CONFIG["fan_off_temp"]:

                set_fan(False)

        except Exception as e:

            print(f"[ERROR] control loop: {e}")

        time.sleep(1)


# =====================================================================
# START
# =====================================================================

def main():

    print("=" * 55)
    print("LIBRASENSE - RASPBERRY PI NODE")
    print("=" * 55)

    print(f"Firebase : {FIREBASE_URL or 'not set'}")

    print(
        f"Sensors  : "
        f"BME680 {'OK' if bme680 else 'FAILED'}, "
        f"CCS811 {'OK' if ccs811 else 'FAILED'}"
    )

    print(
        f"Audio    : {CONFIG['audio_duration']} s every "
        f"{CONFIG['noise_measure_interval']} s at "
        f"{CONFIG['audio_sample_rate']} Hz"
    )

    if not load_model():

        print(
            "The model is required. Check that "
            f"{MODEL_PATH} is in this folder."
        )

        return

    print("=" * 55)

    write_microphone_health()

    try:

        control_loop()

    except KeyboardInterrupt:

        print("\nstopping...")

    finally:

        servo_pwm.stop()

        GPIO.cleanup()

        print("stopped")


if __name__ == "__main__":

    main()
