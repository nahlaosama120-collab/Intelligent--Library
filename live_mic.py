import os
import time
import random
from datetime import datetime, timezone

import numpy as np
import librosa
import sounddevice as sd
import joblib
import requests

# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
MODEL_PATH = "library_audio_model2.joblib"
SAMPLE_RATE = 22050
DURATION = 4.0

FIREBASE_URL = "https://intelligent-library-default-rtdb.firebaseio.com"
MICROPHONE_ID = "LAPTOP_MIC_01"

# write one reading to Firebase every this many seconds
READING_INTERVAL = 30

# two noise readings in a row = confirmed noise
NOISE_CONFIRMATIONS_NEEDED = 2


# ---------------------------------------------------------------------
# SIMULATED CO2 (same range the Pi node uses: 400-420 ppm)
# ---------------------------------------------------------------------
CO2_SIM_MIN = 400
CO2_SIM_MAX = 420

_co2_value = 409.0


def simulated_co2():

    global _co2_value

    _co2_value += random.uniform(-2.2, 2.2)

    if _co2_value < CO2_SIM_MIN:
        _co2_value = CO2_SIM_MIN + random.uniform(0.4, 2.5)

    if _co2_value > CO2_SIM_MAX:
        _co2_value = CO2_SIM_MAX - random.uniform(0.4, 2.5)

    return int(round(_co2_value))


# ---------------------------------------------------------------------
# FIREBASE
# ---------------------------------------------------------------------
def utc_now():

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def firebase_put(path, payload):

    url = f"{FIREBASE_URL}/{path}.json"

    try:

        response = requests.put(url, json=payload, timeout=5)

        if response.status_code not in (200, 201):

            print(
                f"[FIREBASE] write failed {path}: "
                f"{response.status_code} {response.text[:120]}"
            )

    except Exception as error:

        print(f"[FIREBASE] write failed {path}: {error}")


def write_noise_state(state):

    firebase_put(
        "library/noise_state",
        {
            "noise_active": state["status"] == "confirmed",
            "confirmation_count": state["confirmations"],
            "last_classification": state["classification"],
            "last_confidence": state["confidence"],
            "last_noise_score": state["noise_score"],
            "last_alert_at": state["last_alert_iso"],
            "updated_at": utc_now()
        }
    )


def write_reading(sound_db):

    created_at = utc_now()

    key = created_at.replace(":", "-").replace("+", "_")

    firebase_put(
        f"library/readings/{key}",
        {
            "id": int(time.time()),
            "temperature": None,
            "co2": simulated_co2(),
            "sound_db": round(float(sound_db), 1),
            "data_source": "real",
            "created_at": created_at
        }
    )


def write_alert(confidence, noise_score, rms_value, message):

    event_id = int(time.time())

    created_at = utc_now()

    firebase_put(
        f"library/alerts/{event_id}",
        {
            "id": event_id,
            "classification": "Noise",
            "confidence": confidence,
            "noise_score": noise_score,
            "rms_value": rms_value,
            "duration_seconds": round(DURATION, 1),
            "severity": "warning",
            "status": "active",
            "message": message,
            "microphone_id": MICROPHONE_ID,
            "is_confirmed": 1,
            "created_at": created_at
        }
    )

    firebase_put(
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


def write_microphone_health(online=True, note=""):

    firebase_put(
        f"library/microphone",
        {
            "id": MICROPHONE_ID,
            "online": 1 if online else 0,
            "note": note,
            "updated_at": utc_now()
        }
    )


# ---------------------------------------------------------------------
# AUDIO -> FEATURES -> MODEL  (unchanged from the original script)
# ---------------------------------------------------------------------
def extract_features(y, sr=SAMPLE_RATE):

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

    mfcc_mean = np.mean(mfcc, axis=1)

    mfcc_std = np.std(mfcc, axis=1)

    return np.concatenate([mfcc_mean, mfcc_std])


def sound_level(y):

    rms = float(np.sqrt(np.mean(y ** 2)))

    if rms > 0:
        db = 20 * np.log10(rms) + 94.0
        db = max(30.0, min(110.0, float(db)))
    else:
        db = 35.0

    return rms, db


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main():

    model = joblib.load(MODEL_PATH)

    print("شغال وبيسمع من مايك اللاب كل 4 ثواني... (دوس Ctrl + C للإيقاف)")
    print(f"Firebase: {FIREBASE_URL}")
    print("-" * 55)

    write_microphone_health(True, "laptop microphone")

    state = {
        "status": "quiet",
        "confirmations": 0,
        "classification": None,
        "confidence": None,
        "noise_score": None,
        "last_alert_iso": None
    }

    last_reading = 0.0
    last_alert = 0.0

    try:

        while True:

            audio = sd.rec(
                int(DURATION * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
            )

            sd.wait()

            y = audio.flatten()

            feats = extract_features(y, SAMPLE_RATE).reshape(1, -1)

            pred = int(model.predict(feats)[0])

            probs = model.predict_proba(feats)[0]

            label = "noise (دوشة)" if pred == 1 else "library_normal (مكتبة هادية)"

            conf = probs[pred] * 100

            rms, db = sound_level(y)

            classification = "Noise" if pred == 1 else "Normal"

            state["classification"] = classification
            state["confidence"] = round(float(conf), 1)
            state["noise_score"] = round(float(probs[1]) if len(probs) > 1 else 0.0, 4)

            now = time.time()

            # two noise readings in a row = confirmed
            if classification == "Noise":

                state["confirmations"] += 1

                if (
                    state["confirmations"] >= NOISE_CONFIRMATIONS_NEEDED
                    and state["status"] != "confirmed"
                    and now - last_alert > 180
                ):

                    state["status"] = "confirmed"
                    state["last_alert_iso"] = utc_now()
                    last_alert = now

                    write_alert(
                        state["confidence"],
                        state["noise_score"],
                        round(rms, 6),
                        "Noise confirmed by the laptop microphone"
                    )

            else:

                state["confirmations"] = 0
                state["status"] = "quiet"

            write_noise_state(state)

            if now - last_reading >= READING_INTERVAL:

                last_reading = now

                write_reading(db)

                print(f"[FIREBASE] reading: co2 {simulated_co2()} ppm, {db:.1f} dB")

            print(
                f"[{time.strftime('%H:%M:%S')}] {label} | الثقة: {conf:.1f}%"
                f" | {db:.1f} dB"
            )

    except KeyboardInterrupt:

        print("\nتم الإيقاف.")

        write_microphone_health(False, "stopped")


if __name__ == "__main__":
    main()
