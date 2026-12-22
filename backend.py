
"""
LibraSense / Intelligent Library - Flask Backend

Run:
    python backend.py

Dashboard:
    http://127.0.0.1:5000/

Dashboard alternatives:
    http://127.0.0.1:5000/dashboard
    http://127.0.0.1:5000/dashboard.html

Diagnostics:
    http://127.0.0.1:5000/api/debug/routes
    http://127.0.0.1:5000/api/health

AI model:
    20 MFCC means + 20 MFCC standard deviations = 40 features
    Class 0 = Normal
    Class 1 = Noise

Noise monitoring:
    Two consecutive qualifying Noise readings confirm noise.
    First notification is created when noise is confirmed.
    Repeat notification interval is 180 seconds.
    A Normal reading resets the monitoring cycle.

Important:
    Noise monitoring is library-wide.
    Microphone IDs are used only for microphone health.
    Notifications are stored in the website database.
    Actuator commands are queued only.
    No physical hardware is controlled by this backend.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS

import firebase_sync

try:
    import librosa
except Exception:
    librosa = None

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "library.db"
MODEL_PATH = BASE_DIR / "library_audio_model.joblib"
DASHBOARD_PATH = BASE_DIR / "dashboard.html"

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

CORS(app)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("librasense")

db_lock = threading.RLock()
noise_state_lock = threading.RLock()

audio_model = None
model_load_error = None

MEASUREMENT_INTERVAL_SECONDS = 40
REPEAT_ALERT_INTERVAL_SECONDS = 180

DEFAULT_REQUIRED_NOISE_STREAK = 2
MIN_NOISE_RMS = 0.02

noise_state = {
    "noise_active": False,
    "confirmation_count": 0,

    "first_noise_at": None,
    "first_alert_at": None,
    "last_alert_at": None,

    "noise_started_monotonic": None,
    "last_alert_monotonic": None,

    "noise_duration_seconds": 0.0,

    "last_classification": None,
    "last_measurement_at": None,

    "last_alert_event_id": None,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )


def as_float(
    value: Any,
    default: float | None = None
) -> float | None:

    try:
        if value is None or value == "":
            return default

        result = float(value)

        return result if np.isfinite(result) else default

    except (TypeError, ValueError):
        return default


def as_int(
    value: Any,
    default: int | None = None
) -> int | None:

    try:
        if value is None or value == "":
            return default

        return int(value)

    except (TypeError, ValueError):
        return default


def json_error(message: str, status: int = 400):
    return jsonify({
        "success": False,
        "error": message
    }), status


def get_db() -> sqlite3.Connection:

    connection = sqlite3.connect(
        str(DATABASE_PATH),
        timeout=20
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def row_to_dict(row):

    return dict(row) if row is not None else None


def table_columns(connection, table: str) -> set[str]:

    rows = connection.execute(
        f"PRAGMA table_info({table})"
    ).fetchall()

    return {
        row["name"]
        for row in rows
    }


def add_column_if_missing(
    connection,
    table,
    column,
    definition
):

    if column not in table_columns(connection, table):

        connection.execute(
            f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
        )

def init_database():

    """
    Create missing tables and safely migrate existing database.

    Existing records are preserved.
    This function does not delete or reset library.db.
    """

    with db_lock:

        connection = get_db()

        try:

            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS noise_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    table_id TEXT,
                    classification TEXT NOT NULL,
                    confidence REAL,
                    noise_score REAL,
                    severity TEXT DEFAULT 'normal',
                    status TEXT DEFAULT 'active',
                    message TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS environment_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    temperature REAL,
                    co2 REAL,
                    created_at TEXT NOT NULL,
                    data_source TEXT DEFAULT 'unknown'
                );

                CREATE TABLE IF NOT EXISTS occupancy_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    table_id TEXT,
                    occupied INTEGER NOT NULL DEFAULT 0,
                    people_count INTEGER,
                    created_at TEXT NOT NULL,
                    data_source TEXT DEFAULT 'unknown'
                );

                CREATE TABLE IF NOT EXISTS actuator_status (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actuator_name TEXT NOT NULL UNIQUE,
                    state TEXT NOT NULL DEFAULT 'off',
                    mode TEXT DEFAULT 'automatic',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS actuator_commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actuator_name TEXT NOT NULL,
                    command TEXT NOT NULL,
                    value TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    acknowledged_at TEXT
                );

                CREATE TABLE IF NOT EXISTS settings (
                    setting_key TEXT PRIMARY KEY,
                    setting_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS microphone_status (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    table_id TEXT UNIQUE,
                    online INTEGER NOT NULL DEFAULT 1,
                    last_seen TEXT NOT NULL,
                    note TEXT,
                    microphone_id TEXT
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id INTEGER,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    notification_type TEXT NOT NULL DEFAULT 'noise',
                    status TEXT NOT NULL DEFAULT 'New',
                    created_at TEXT NOT NULL,
                    read_at TEXT,
                    FOREIGN KEY(event_id) REFERENCES noise_events(id)
                );
                """
            )

            # Safe migrations for older database versions.

            add_column_if_missing(
                connection,
                "noise_events",
                "rms_value",
                "REAL"
            )

            add_column_if_missing(
                connection,
                "noise_events",
                "duration_seconds",
                "REAL"
            )

            add_column_if_missing(
                connection,
                "noise_events",
                "microphone_id",
                "TEXT"
            )

            add_column_if_missing(
                connection,
                "noise_events",
                "is_confirmed",
                "INTEGER DEFAULT 1"
            )

            add_column_if_missing(
                connection,
                "environment_readings",
                "data_source",
                "TEXT DEFAULT 'unknown'"
            )

            add_column_if_missing(
                connection,
                "occupancy_readings",
                "data_source",
                "TEXT DEFAULT 'unknown'"
            )

            add_column_if_missing(
                connection,
                "microphone_status",
                "microphone_id",
                "TEXT"
            )

            # Remove settings for features that no longer exist,
            # from databases created by earlier versions.
            connection.execute(
                """
                DELETE FROM settings
                WHERE setting_key IN (
                    'light_min_lux',
                    'humidity_target'
                )
                """
            )

            connection.execute(
                """
                UPDATE microphone_status
                SET microphone_id = COALESCE(
                    microphone_id,
                    table_id,
                    'microphone-1'
                )
                WHERE microphone_id IS NULL
                   OR microphone_id = ''
                """
            )

            defaults = {
                "noise_threshold": 0.65,
                "required_noise_streak": 2,
                "minimum_noise_rms": MIN_NOISE_RMS,
                "temperature_target": 25,
                "co2_limit": 1000,
                "notifications_enabled": True,
            }

            for key, value in defaults.items():

                connection.execute(
                    """
                    INSERT OR IGNORE INTO settings
                    (
                        setting_key,
                        setting_value,
                        updated_at
                    )
                    VALUES (?, ?, ?)
                    """,
                    (
                        key,
                        json.dumps(value),
                        utc_now()
                    )
                )

            for actuator in ("fan", "window", "lights"):

                connection.execute(
                    """
                    INSERT OR IGNORE INTO actuator_status
                    (
                        actuator_name,
                        state,
                        mode,
                        updated_at
                    )
                    VALUES (?, 'off', 'automatic', ?)
                    """,
                    (
                        actuator,
                        utc_now()
                    )
                )

            connection.commit()

            logger.info("Database initialized successfully.")

        finally:
            connection.close()

def load_model():

    global audio_model
    global model_load_error

    if not MODEL_PATH.is_file():

        audio_model = None

        model_load_error = (
            f"Model file not found: {MODEL_PATH}"
        )

        logger.warning(model_load_error)

        return

    try:

        audio_model = joblib.load(MODEL_PATH)

        model_load_error = None

        logger.info(
            "AI model loaded: %s",
            MODEL_PATH
        )

        logger.info(
            "Model classes: %s",
            getattr(audio_model, "classes_", "unknown")
        )

        logger.info(
            "Model expects %s features",
            getattr(audio_model, "n_features_in_", "unknown")
        )

        expected = getattr(
            audio_model,
            "n_features_in_",
            40
        )

        if int(expected) != 40:

            logger.error(
                "Model expects %s features, but backend generates 40.",
                expected
            )

    except Exception as exc:

        audio_model = None

        model_load_error = str(exc)

        logger.exception("Could not load AI model.")


def extract_audio_features(audio_path: str):

    """
    Training-compatible feature extraction:

    - Mono audio
    - Sample rate: 22050 Hz
    - Duration: 4 seconds
    - 20 MFCC coefficients
    - 20 MFCC means
    - 20 MFCC standard deviations

    Total: 40 features.

    RMS is calculated separately.
    RMS is NOT added to the model feature vector.
    """

    if librosa is None:

        raise RuntimeError(
            "librosa is unavailable. "
            "Install the requirements.txt dependencies."
        )

    signal, sample_rate = librosa.load(
        audio_path,
        sr=22050,
        duration=4.0,
        mono=True
    )

    if signal.size == 0:

        raise ValueError(
            "The uploaded audio file is empty."
        )

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=20
    )

    mfcc_mean = np.mean(
        mfcc,
        axis=1
    )

    mfcc_std = np.std(
        mfcc,
        axis=1
    )

    features = np.concatenate(
        [
            mfcc_mean,
            mfcc_std
        ]
    ).astype(np.float32)

    rms_value = float(
        np.mean(
            librosa.feature.rms(y=signal)
        )
    )

    if features.shape[0] != 40:

        raise ValueError(
            f"Expected 40 features, got {features.shape[0]}."
        )

    return features.reshape(1, 40), rms_value


def classify_audio_file(audio_path: str):

    if audio_model is None:

        raise RuntimeError(
            model_load_error or "AI model is not available."
        )

    features, rms_value = extract_audio_features(
        audio_path
    )

    expected = getattr(
        audio_model,
        "n_features_in_",
        40
    )

    if int(expected) != 40 or features.shape[1] != int(expected):

        raise ValueError(
            f"Model/backend feature mismatch: "
            f"model expects {expected}; "
            f"backend generated {features.shape[1]}."
        )

    prediction = audio_model.predict(features)[0]

    confidence = None
    noise_score = None

    if hasattr(audio_model, "predict_proba"):

        probabilities = audio_model.predict_proba(
            features
        )[0]

        confidence = float(
            np.max(probabilities)
        )

        classes = list(
            getattr(audio_model, "classes_", [])
        )

        for index, class_value in enumerate(classes):

            if str(class_value).strip().lower() in {
                "1",
                "1.0",
                "noise"
            }:

                noise_score = float(
                    probabilities[index]
                )

                break

    raw = str(prediction).strip().lower()

    if raw in {
        "1",
        "1.0",
        "noise",
        "true",
        "yes"
    }:

        classification = "Noise"

    elif raw in {
        "0",
        "0.0",
        "normal",
        "false",
        "no"
    }:

        classification = "Normal"

    else:

        raise ValueError(
            f"Unexpected model class {prediction!r}; "
            "expected 0 or 1."
        )

    return {
        "classification": classification,
        "raw_prediction": str(prediction),
        "confidence": confidence,
        "noise_score": noise_score,
        "rms_value": rms_value,
        "feature_count": int(features.shape[1])
    }

def read_settings():

    connection = get_db()

    try:

        rows = connection.execute(
            """
            SELECT setting_key, setting_value
            FROM settings
            """
        ).fetchall()

        output = {}

        for row in rows:

            try:

                output[row["setting_key"]] = json.loads(
                    row["setting_value"]
                )

            except (
                TypeError,
                json.JSONDecodeError
            ):

                output[row["setting_key"]] = (
                    row["setting_value"]
                )

        return output

    finally:
        connection.close()


def update_settings(values: dict):

    allowed = {
        "noise_threshold",
        "required_noise_streak",
        "minimum_noise_rms",
        "temperature_target",
        "co2_limit",
        "notifications_enabled",
    }

    connection = get_db()

    try:

        for key, value in values.items():

            if key not in allowed:
                continue

            connection.execute(
                """
                INSERT INTO settings
                (
                    setting_key,
                    setting_value,
                    updated_at
                )
                VALUES (?, ?, ?)

                ON CONFLICT(setting_key)
                DO UPDATE SET
                    setting_value=excluded.setting_value,
                    updated_at=excluded.updated_at
                """,
                (
                    key,
                    json.dumps(value),
                    utc_now()
                )
            )

        connection.commit()

    finally:
        connection.close()

    return read_settings()


def reset_noise_state():

    """
    Reset the library-wide noise monitoring cycle.
    """

    with noise_state_lock:

        noise_state.update({

            "noise_active": False,

            "confirmation_count": 0,

            "first_noise_at": None,
            "first_alert_at": None,
            "last_alert_at": None,

            "noise_started_monotonic": None,
            "last_alert_monotonic": None,

            "noise_duration_seconds": 0.0,

            "last_classification": "Normal",
            "last_measurement_at": utc_now(),

            "last_alert_event_id": None,

        })


def get_noise_state_snapshot():

    try:

        settings = read_settings()

    except Exception:

        logger.warning(
            "Could not read settings for the noise state snapshot.",
            exc_info=True
        )

        settings = {}

    with noise_state_lock:

        current = dict(noise_state)

        if (
            current["noise_active"]
            and current["noise_started_monotonic"] is not None
        ):

            duration = (
                time.monotonic()
                - current["noise_started_monotonic"]
            )

            current["noise_duration_seconds"] = max(
                0.0,
                duration
            )

        last_alert = current["last_alert_monotonic"]

        if (
            current["noise_active"]
            and last_alert is not None
        ):

            elapsed = (
                time.monotonic()
                - last_alert
            )

            current["next_alert_in_seconds"] = max(
                0.0,
                REPEAT_ALERT_INTERVAL_SECONDS - elapsed
            )

        else:

            current["next_alert_in_seconds"] = None

        current.pop(
            "noise_started_monotonic",
            None
        )

        current.pop(
            "last_alert_monotonic",
            None
        )

        current["measurement_interval_seconds"] = (
            MEASUREMENT_INTERVAL_SECONDS
        )

        current["repeat_alert_interval_seconds"] = (
            REPEAT_ALERT_INTERVAL_SECONDS
        )

        current["scope"] = "library-wide"

        # The dashboard reads these three values from this snapshot.

        current["required_noise_streak"] = (
            as_int(
                settings.get(
                    "required_noise_streak",
                    DEFAULT_REQUIRED_NOISE_STREAK
                ),
                DEFAULT_REQUIRED_NOISE_STREAK
            )
            or DEFAULT_REQUIRED_NOISE_STREAK
        )

        current["noise_threshold"] = as_float(
            settings.get("noise_threshold"),
            0.65
        )

        current["minimum_noise_rms"] = as_float(
            settings.get("minimum_noise_rms"),
            MIN_NOISE_RMS
        )

        return current


def evaluate_noise_reading(
    classification: str,
    rms_value: float | None,
    noise_score: float | None
):

    """
    Evaluate one incoming reading.

    First qualifying Noise reading:
        Wait for confirmation.

    Second consecutive qualifying Noise reading:
        Confirm noise and trigger first alert.

    Continuing Noise:
        Repeat alert after 180 seconds.

    Normal or rejected Noise:
        Reset the monitoring cycle.
    """

    settings = read_settings()

    required = max(
        1,
        as_int(
            settings.get(
                "required_noise_streak",
                DEFAULT_REQUIRED_NOISE_STREAK
            ),
            DEFAULT_REQUIRED_NOISE_STREAK
        ) or DEFAULT_REQUIRED_NOISE_STREAK
    )

    minimum_rms = as_float(
        settings.get("minimum_noise_rms"),
        MIN_NOISE_RMS
    )

    threshold = as_float(
        settings.get("noise_threshold"),
        0.65
    )

    candidate = (
        str(classification).strip().lower()
        == "noise"
    )

    if (
        rms_value is not None
        and minimum_rms is not None
    ):

        candidate = (
            candidate
            and rms_value >= minimum_rms
        )

    if (
        noise_score is not None
        and threshold is not None
    ):

        candidate = (
            candidate
            and noise_score >= threshold
        )

    now_iso = utc_now()
    now_monotonic = time.monotonic()

    if not candidate:

        reset_noise_state()

        return {
            "confirmed": False,
            "alert_triggered": False,
            "first_alert": False,
            "duration_seconds": 0.0
        }

    with noise_state_lock:

        if noise_state["confirmation_count"] == 0:

            noise_state["first_noise_at"] = now_iso

        noise_state["confirmation_count"] += 1

        noise_state["last_classification"] = "Noise"
        noise_state["last_measurement_at"] = now_iso

        # Waiting for enough consecutive readings.
        if noise_state["confirmation_count"] < required:

            return {
                "confirmed": False,
                "alert_triggered": False,
                "first_alert": False,
                "duration_seconds": 0.0
            }

        # First confirmation.
        if not noise_state["noise_active"]:

            noise_state["noise_active"] = True

            noise_state["first_alert_at"] = now_iso
            noise_state["last_alert_at"] = now_iso

            noise_state["noise_started_monotonic"] = (
                now_monotonic
            )

            noise_state["last_alert_monotonic"] = (
                now_monotonic
            )

            noise_state["noise_duration_seconds"] = 0.0

            return {
                "confirmed": True,
                "alert_triggered": True,
                "first_alert": True,
                "duration_seconds": 0.0
            }

        # Noise is already confirmed.
        started = noise_state[
            "noise_started_monotonic"
        ]

        duration = (
            now_monotonic - started
            if started is not None
            else 0.0
        )

        duration = max(0.0, duration)

        noise_state["noise_duration_seconds"] = duration

        last_alert = noise_state[
            "last_alert_monotonic"
        ]

        # Repeat alert after the configured interval.
        if (
            last_alert is not None
            and now_monotonic - last_alert
            >= REPEAT_ALERT_INTERVAL_SECONDS
        ):

            noise_state["last_alert_at"] = now_iso

            noise_state["last_alert_monotonic"] = (
                now_monotonic
            )

            return {
                "confirmed": True,
                "alert_triggered": True,
                "first_alert": False,
                "duration_seconds": duration
            }

        return {
            "confirmed": True,
            "alert_triggered": False,
            "first_alert": False,
            "duration_seconds": duration
        }

def save_noise_event(
    classification,
    confidence=None,
    noise_score=None,
    rms_value=None,
    duration_seconds=None,
    message=None,
    microphone_id=None,
    is_confirmed=False,
    create_notification=False
):

    classification = (
        str(classification).strip().title()
    )

    if classification not in {"Noise", "Normal"}:

        raise ValueError(
            "classification must be Noise or Normal."
        )

    is_noise = classification == "Noise"

    severity = (
        "warning"
        if is_noise and is_confirmed
        else "normal"
    )

    created_at = utc_now()

    settings = read_settings()

    notification_created = False

    connection = get_db()

    try:

        cursor = connection.execute(
            """
            INSERT INTO noise_events
            (
                table_id,
                classification,
                confidence,
                noise_score,
                severity,
                status,
                message,
                created_at,
                rms_value,
                duration_seconds,
                microphone_id,
                is_confirmed
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Library-wide",
                classification,
                confidence,
                noise_score,
                severity,
                (
                    "active"
                    if is_noise and is_confirmed
                    else "resolved"
                ),
                message,
                created_at,
                rms_value,
                duration_seconds,
                microphone_id,
                1 if is_confirmed else 0
            )
        )

        event_id = int(cursor.lastrowid)

        # Only create a notification when explicitly requested.
        if (
            is_noise
            and is_confirmed
            and create_notification
            and settings.get("notifications_enabled", True)
        ):

            notification_message = (
                message
                or "The AI system confirmed a noise event in the library."
            )

            notification_cursor = connection.execute(
                """
                INSERT INTO notifications
                (
                    event_id,
                    title,
                    message,
                    notification_type,
                    status,
                    created_at
                )
                VALUES (?, ?, ?, 'noise', 'New', ?)
                """,
                (
                    event_id,
                    "Noise detected in the library",
                    notification_message,
                    created_at
                )
            )

            notification_id = int(notification_cursor.lastrowid)

            notification_created = True

        connection.commit()

        # Mirror the confirmed alert and its notification to Firebase,
        # off the request path.
        if is_noise and is_confirmed:

            firebase_sync.mirror_alert({
                "id": event_id,
                "classification": classification,
                "confidence": confidence,
                "noise_score": noise_score,
                "rms_value": rms_value,
                "duration_seconds": duration_seconds,
                "severity": severity,
                "status": "active",
                "message": message,
                "microphone_id": microphone_id,
                "is_confirmed": 1,
                "created_at": created_at
            })

        if notification_created:

            firebase_sync.mirror_notification({
                "id": notification_id,
                "event_id": event_id,
                "title": "Noise detected in the library",
                "message": notification_message,
                "notification_type": "noise",
                "status": "New",
                "created_at": created_at
            })

        return event_id, notification_created

    finally:
        connection.close()

def process_library_reading(
    classification,
    confidence=None,
    noise_score=None,
    rms_value=None,
    duration=None,
    message=None,
    microphone_id=None
):

    classification = (
        str(classification).strip().title()
    )

    if classification not in {"Noise", "Normal"}:

        raise ValueError(
            "classification must be Noise or Normal."
        )

    result = evaluate_noise_reading(
        classification,
        rms_value,
        noise_score
    )

    confirmed = result["confirmed"]

    alert_triggered = result["alert_triggered"]

    if classification == "Noise":

        if result["first_alert"]:

            event_message = (
                "Noise confirmed in the library."
            )

        elif alert_triggered:

            event_message = (
                "Noise is still continuing. "
                "Repeat alert interval reached."
            )

        elif confirmed:

            event_message = (
                "Confirmed noise continues; "
                "waiting for repeat alert interval."
            )

        else:

            event_message = (
                "Possible noise detected; "
                "waiting for confirmation."
            )

    else:

        event_message = (
            "Normal library sound level."
        )

    if message:

        event_message = str(message)

    event_id, notification_created = save_noise_event(
        classification=classification,
        confidence=confidence,
        noise_score=noise_score,
        rms_value=rms_value,

        duration_seconds=(
            result["duration_seconds"]
            if confirmed
            else duration
        ),

        message=event_message,
        microphone_id=microphone_id,

        # Only alert-triggering events appear in alert queries.
        is_confirmed=alert_triggered,

        create_notification=alert_triggered
    )

    if alert_triggered:

        with noise_state_lock:

            noise_state["last_alert_event_id"] = event_id

    return {
        "success": True,

        "event_id": event_id,

        "classification": classification,

        "noise_confirmed": confirmed,

        "alert_triggered": alert_triggered,

        "notification_created": notification_created,

        "noise_state": get_noise_state_snapshot(),

        "timestamp": utc_now()
    }


@app.post("/api/library-telemetry")
def receive_library_telemetry():

    """
    JSON:
    {
        "classification": "Noise",
        "confidence": 0.91,
        "noise_score": 0.91,
        "rms_value": 0.04
    }

    Audio upload:
        multipart/form-data
        field name: audio
        optional: microphone_id
    """

    if request.is_json:

        data = request.get_json(silent=True) or {}

        classification = data.get("classification")

        if not classification:

            return json_error(
                "JSON must include classification (Noise or Normal)."
            )

        classification = (
            str(classification).strip().title()
        )

        if classification not in {"Noise", "Normal"}:

            return json_error(
                "classification must be Noise or Normal."
            )

        try:

            result = process_library_reading(
                classification=classification,

                confidence=as_float(
                    data.get("confidence")
                ),

                noise_score=as_float(
                    data.get("noise_score")
                ),

                rms_value=as_float(
                    data.get(
                        "rms_value",
                        data.get("rms")
                    )
                ),

                duration=as_float(
                    data.get("duration_seconds")
                ),

                message=data.get("message"),

                microphone_id=str(
                    data.get("microphone_id")
                    or "manual-source"
                )
            )

            return jsonify(result), 201

        except Exception:

            logger.exception(
                "Could not process JSON telemetry."
            )

            return json_error(
                "Could not process telemetry.",
                500
            )

    uploaded = request.files.get("audio")

    if uploaded is None:

        return json_error(
            "Send JSON telemetry or multipart/form-data with an audio file."
        )

    microphone_id = str(
        request.form.get("microphone_id")
        or "microphone-1"
    )

    suffix = (
        Path(uploaded.filename or "audio.wav").suffix
        or ".wav"
    )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
            dir=str(BASE_DIR)
        ) as temporary:

            temp_path = temporary.name

            uploaded.save(temp_path)

        ai_result = classify_audio_file(
            temp_path
        )

        response = process_library_reading(
            classification=ai_result["classification"],

            confidence=ai_result["confidence"],

            noise_score=ai_result["noise_score"],

            rms_value=ai_result["rms_value"],

            duration=as_float(
                request.form.get("duration_seconds")
            ),

            message="AI classification from uploaded audio",

            microphone_id=microphone_id
        )

        response.update(ai_result)

        return jsonify(response), 201

    except Exception as exc:

        logger.exception(
            "Audio telemetry failed."
        )

        return json_error(
            str(exc),
            503 if audio_model is None else 400
        )

    finally:

        if temp_path and os.path.exists(temp_path):

            try:

                os.remove(temp_path)

            except OSError:

                logger.warning(
                    "Could not remove temporary audio file: %s",
                    temp_path
                )


@app.get("/api/library-telemetry")
def get_library_telemetry():

    limit = min(
        max(
            as_int(request.args.get("limit"), 100) or 100,
            1
        ),
        1000
    )

    connection = get_db()

    try:

        events = connection.execute(
            """
            SELECT *
            FROM noise_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

        latest = connection.execute(
            """
            SELECT *
            FROM noise_events
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

        alerts = connection.execute(
            """
            SELECT *
            FROM noise_events
            WHERE classification='Noise'
              AND is_confirmed=1
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

        return jsonify({

            "scope": "library-wide",

            "latest": row_to_dict(latest) or {},

            "latest_by_table": (
                {"Library": row_to_dict(latest)}
                if latest else {}
            ),

            "events": [
                dict(row) for row in events
            ],

            "alerts": [
                dict(row) for row in alerts
            ],

            "noise_state": get_noise_state_snapshot()

        })

    finally:
        connection.close()


@app.get("/api/noise-monitor/status")
def noise_monitor_status():

    return jsonify(
        get_noise_state_snapshot()
    )

@app.get("/api/alerts")
def get_alerts():

    limit = min(
        max(
            as_int(request.args.get("limit"), 100) or 100,
            1
        ),
        1000
    )

    connection = get_db()

    try:

        rows = connection.execute(
            """
            SELECT *
            FROM noise_events
            WHERE classification='Noise'
              AND is_confirmed=1
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

        return jsonify([
            dict(row) for row in rows
        ])

    finally:
        connection.close()


@app.patch("/api/alerts/<int:alert_id>")
def update_alert(alert_id):

    data = request.get_json(silent=True) or {}

    status = data.get("status")

    allowed = {
        "active",
        "acknowledged",
        "resolved",
        "dismissed"
    }

    if status not in allowed:

        return json_error(
            "status must be active, acknowledged, resolved, or dismissed."
        )

    connection = get_db()

    try:

        cursor = connection.execute(
            """
            UPDATE noise_events
            SET status=?
            WHERE id=?
            """,
            (status, alert_id)
        )

        connection.commit()

        if cursor.rowcount == 0:

            return json_error(
                "Alert not found.",
                404
            )

        return jsonify({
            "success": True,
            "id": alert_id,
            "status": status
        })

    finally:
        connection.close()

@app.get("/api/notifications")
def get_notifications():

    limit = min(
        max(
            as_int(request.args.get("limit"), 100) or 100,
            1
        ),
        1000
    )

    status = request.args.get("status")

    connection = get_db()

    try:

        if status:

            rows = connection.execute(
                """
                SELECT *
                FROM notifications
                WHERE status=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (status, limit)
            ).fetchall()

        else:

            rows = connection.execute(
                """
                SELECT *
                FROM notifications
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,)
            ).fetchall()

        unread = connection.execute(
            """
            SELECT COUNT(*) AS n
            FROM notifications
            WHERE status='New'
            """
        ).fetchone()["n"]

        return jsonify({

            "notifications": [
                dict(row) for row in rows
            ],

            "unread_count": unread,

            "delivery": "in-site"

        })

    finally:
        connection.close()


@app.patch("/api/notifications/<int:notification_id>")
def update_notification(notification_id):

    data = request.get_json(silent=True) or {}

    status = data.get("status")

    status_map = {
        "New": "New",
        "Under Review": "Under Review",
        "Notified": "Notified",
        "read": "Notified",
        "new": "New",
        "under_review": "Under Review",
        "notified": "Notified"
    }

    if status not in status_map:

        return json_error(
            "status must be New, Under Review, or Notified."
        )

    normalized = status_map[status]

    connection = get_db()

    try:

        cursor = connection.execute(
            """
            UPDATE notifications
            SET status=?,
                read_at=?
            WHERE id=?
            """,
            (
                normalized,
                (
                    utc_now()
                    if normalized == "Notified"
                    else None
                ),
                notification_id
            )
        )

        connection.commit()

        if cursor.rowcount == 0:

            return json_error(
                "Notification not found.",
                404
            )

        return jsonify({
            "success": True,
            "id": notification_id,
            "status": normalized
        })

    finally:
        connection.close()

@app.post("/api/environment")
def add_environment_reading():

    data = request.get_json(silent=True) or {}

    values = (
        as_float(data.get("temperature")),
        as_float(data.get("co2"))
    )

    if all(value is None for value in values):

        return json_error(
            "Provide at least one environment measurement."
        )

    source = str(
        data.get("data_source") or "unknown"
    ).lower()

    if source not in {
        "real",
        "simulated",
        "unknown"
    }:

        return json_error(
            "data_source must be real, simulated, or unknown."
        )

    connection = get_db()

    try:

        created_at = utc_now()

        cursor = connection.execute(
            """
            INSERT INTO environment_readings
            (
                temperature,
                co2,
                created_at,
                data_source
            )
            VALUES (?, ?, ?, ?)
            """,
            (*values, created_at, source)
        )

        connection.commit()

        # Mirror to Firebase off the request path.
        firebase_sync.mirror_environment({
            "id": cursor.lastrowid,
            "temperature": values[0],
            "co2": values[1],
            "data_source": source,
            "created_at": created_at
        })

        return jsonify({
            "success": True,
            "id": cursor.lastrowid,
            "data_source": source
        }), 201

    finally:
        connection.close()


@app.get("/api/environment")
def get_environment_readings():

    limit = min(
        max(
            as_int(request.args.get("limit"), 100) or 100,
            1
        ),
        1000
    )

    connection = get_db()

    try:

        rows = connection.execute(
            """
            SELECT
                id,
                temperature,
                co2,
                created_at,
                data_source
            FROM environment_readings
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

        return jsonify([
            dict(row) for row in rows
        ])

    finally:
        connection.close()


@app.get("/api/environment/latest")
def latest_environment_reading():

    connection = get_db()

    try:

        row = connection.execute(
            """
            SELECT
                id,
                temperature,
                co2,
                created_at,
                data_source
            FROM environment_readings
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

        return jsonify(
            row_to_dict(row) or {}
        )

    finally:
        connection.close()

@app.post("/api/occupancy")
def add_occupancy_reading():

    data = request.get_json(silent=True) or {}

    occupied_value = data.get("occupied")

    people_count = as_int(
        data.get("people_count")
    )

    if (
        occupied_value is None
        and people_count is None
    ):

        return json_error(
            "Provide occupied or people_count."
        )

    if occupied_value is not None:

        occupied = (
            1
            if str(occupied_value).lower()
            in {"1", "true", "yes", "on"}
            else 0
        )

    else:

        occupied = int(
            (people_count or 0) > 0
        )

    source = str(
        data.get("data_source") or "unknown"
    ).lower()

    if source not in {
        "real",
        "simulated",
        "unknown"
    }:

        return json_error(
            "data_source must be real, simulated, or unknown."
        )

    connection = get_db()

    try:

        created_at = utc_now()

        cursor = connection.execute(
            """
            INSERT INTO occupancy_readings
            (
                table_id,
                occupied,
                people_count,
                created_at,
                data_source
            )
            VALUES ('Library-wide', ?, ?, ?, ?)
            """,
            (
                occupied,
                people_count,
                created_at,
                source
            )
        )

        connection.commit()

        # Mirror to Firebase off the request path.
        firebase_sync.mirror_occupancy({
            "id": cursor.lastrowid,
            "occupied": occupied,
            "people_count": people_count,
            "data_source": source,
            "created_at": created_at
        })

        return jsonify({
            "success": True,
            "id": cursor.lastrowid,
            "data_source": source
        }), 201

    finally:
        connection.close()


@app.get("/api/occupancy")
def get_occupancy_readings():

    limit = min(
        max(
            as_int(request.args.get("limit"), 100) or 100,
            1
        ),
        1000
    )

    connection = get_db()

    try:

        rows = connection.execute(
            """
            SELECT *
            FROM occupancy_readings
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

        return jsonify([
            dict(row) for row in rows
        ])

    finally:
        connection.close()


@app.get("/api/occupancy/latest")
def latest_occupancy_readings():

    connection = get_db()

    try:

        row = connection.execute(
            """
            SELECT *
            FROM occupancy_readings
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

        return jsonify(
            row_to_dict(row) or {}
        )

    finally:
        connection.close()

@app.post("/api/microphones/heartbeat")
def microphone_heartbeat():

    data = request.get_json(silent=True) or {}

    microphone_id = data.get(
        "microphone_id",
        data.get("table_id")
    )

    if not microphone_id:

        return json_error(
            "microphone_id is required."
        )

    online = (
        1 if data.get("online", True) else 0
    )

    note = data.get("note")

    timestamp = utc_now()

    connection = get_db()

    try:

        connection.execute(
            """
            INSERT INTO microphone_status
            (
                table_id,
                microphone_id,
                online,
                last_seen,
                note
            )
            VALUES (?, ?, ?, ?, ?)

            ON CONFLICT(table_id)
            DO UPDATE SET
                microphone_id=excluded.microphone_id,
                online=excluded.online,
                last_seen=excluded.last_seen,
                note=excluded.note
            """,
            (
                str(microphone_id),
                str(microphone_id),
                online,
                timestamp,
                note
            )
        )

        connection.commit()

        return jsonify({
            "success": True,
            "microphone_id": str(microphone_id)
        })

    finally:
        connection.close()


@app.get("/api/microphones/status")
def get_microphone_status():

    connection = get_db()

    try:

        rows = connection.execute(
            """
            SELECT
                id,
                COALESCE(microphone_id, table_id)
                    AS microphone_id,
                online,
                last_seen,
                note
            FROM microphone_status
            ORDER BY microphone_id
            """
        ).fetchall()

        return jsonify([
            dict(row) for row in rows
        ])

    finally:
        connection.close()

@app.get("/api/actuators/status")
def get_actuator_status():

    connection = get_db()

    try:

        rows = connection.execute(
            """
            SELECT *
            FROM actuator_status
            ORDER BY actuator_name
            """
        ).fetchall()

        return jsonify({

            "hardware_connected": False,

            "execution_note": (
                "Status is database state. "
                "No hardware worker is connected."
            ),

            "actuators": [
                dict(row) for row in rows
            ]

        })

    finally:
        connection.close()


@app.post("/api/actuators/status")
def set_actuator_status():

    data = request.get_json(silent=True) or {}

    name = data.get(
        "actuator_name",
        data.get("name")
    )

    state = data.get("state")

    if not name or state is None:

        return json_error(
            "actuator_name and state are required."
        )

    connection = get_db()

    try:

        connection.execute(
            """
            INSERT INTO actuator_status
            (
                actuator_name,
                state,
                mode,
                updated_at
            )
            VALUES (?, ?, ?, ?)

            ON CONFLICT(actuator_name)
            DO UPDATE SET
                state=excluded.state,
                mode=excluded.mode,
                updated_at=excluded.updated_at
            """,
            (
                str(name),
                str(state),
                str(data.get("mode", "automatic")),
                utc_now()
            )
        )

        connection.commit()

        return jsonify({

            "success": True,

            "actuator_name": str(name),

            "state": str(state),

            "physical_execution": False

        })

    finally:
        connection.close()


@app.post("/api/actuators/command")
def create_actuator_command():

    data = request.get_json(silent=True) or {}

    name = data.get(
        "actuator_name",
        data.get("name")
    )

    command = data.get(
        "command",
        data.get("action")
    )

    value = data.get("value")

    if not name or not command:

        return json_error(
            "actuator_name and command are required."
        )

    connection = get_db()

    try:

        cursor = connection.execute(
            """
            INSERT INTO actuator_commands
            (
                actuator_name,
                command,
                value,
                status,
                created_at
            )
            VALUES (?, ?, ?, 'pending', ?)
            """,
            (
                str(name),
                str(command),
                (
                    None
                    if value is None
                    else str(value)
                ),
                utc_now()
            )
        )

        connection.commit()

        return jsonify({

            "success": True,

            "command_id": cursor.lastrowid,

            "status": "pending",

            "physical_execution": False,

            "message": (
                "Command queued only. "
                "A hardware worker is required to execute it."
            )

        }), 201

    finally:
        connection.close()


@app.get("/api/actuators/commands")
def get_actuator_commands():

    status = request.args.get("status")

    limit = min(
        max(
            as_int(request.args.get("limit"), 100) or 100,
            1
        ),
        1000
    )

    connection = get_db()

    try:

        if status:

            rows = connection.execute(
                """
                SELECT *
                FROM actuator_commands
                WHERE status=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (status, limit)
            ).fetchall()

        else:

            rows = connection.execute(
                """
                SELECT *
                FROM actuator_commands
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,)
            ).fetchall()

        return jsonify([
            dict(row) for row in rows
        ])

    finally:
        connection.close()


@app.post("/api/actuators/commands/<int:command_id>/ack")
def acknowledge_actuator_command(command_id):

    data = request.get_json(silent=True) or {}

    status = data.get(
        "status",
        "completed"
    )

    if status not in {
        "completed",
        "failed"
    }:

        return json_error(
            "status must be completed or failed."
        )

    connection = get_db()

    try:

        row = connection.execute(
            """
            SELECT *
            FROM actuator_commands
            WHERE id=?
            """,
            (command_id,)
        ).fetchone()

        if row is None:

            return json_error(
                "Command not found.",
                404
            )

        connection.execute(
            """
            UPDATE actuator_commands
            SET status=?,
                acknowledged_at=?
            WHERE id=?
            """,
            (
                status,
                utc_now(),
                command_id
            )
        )

        if status == "completed":

            connection.execute(
                """
                INSERT INTO actuator_status
                (
                    actuator_name,
                    state,
                    mode,
                    updated_at
                )
                VALUES (?, ?, 'automatic', ?)

                ON CONFLICT(actuator_name)
                DO UPDATE SET
                    state=excluded.state,
                    updated_at=excluded.updated_at
                """,
                (
                    row["actuator_name"],
                    row["value"] or row["command"],
                    utc_now()
                )
            )

        connection.commit()

        return jsonify({

            "success": True,

            "command_id": command_id,

            "status": status,

            "note": (
                "Acknowledgement recorded. "
                "It does not independently prove physical execution."
            )

        })

    finally:
        connection.close()

# 15. SETTINGS ENDPOINTS

@app.get("/api/settings")
def get_settings():

    return jsonify(
        read_settings()
    )


@app.put("/api/settings")
@app.patch("/api/settings")
def save_settings():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return json_error(
            "Request body must be a JSON object."
        )

    return jsonify({

        "success": True,

        "settings": update_settings(data)

    })

@app.get("/api/reports/summary")
def report_summary():

    connection = get_db()

    try:

        total_events = connection.execute(
            """
            SELECT COUNT(*) AS n
            FROM noise_events
            """
        ).fetchone()["n"]

        noise_events = connection.execute(
            """
            SELECT COUNT(*) AS n
            FROM noise_events
            WHERE classification='Noise'
              AND is_confirmed=1
            """
        ).fetchone()["n"]

        active_alerts = connection.execute(
            """
            SELECT COUNT(*) AS n
            FROM notifications
            WHERE status IN ('New', 'Under Review')
            """
        ).fetchone()["n"]

        latest_environment = connection.execute(
            """
            SELECT
                id,
                temperature,
                co2,
                created_at,
                data_source
            FROM environment_readings
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

        latest_occupancy = connection.execute(
            """
            SELECT *
            FROM occupancy_readings
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

        unread_notifications = connection.execute(
            """
            SELECT COUNT(*) AS n
            FROM notifications
            WHERE status='New'
            """
        ).fetchone()["n"]

        by_hour_rows = connection.execute(
            """
            SELECT
                strftime('%H', created_at) AS hour,
                COUNT(*) AS count
            FROM noise_events
            WHERE classification='Noise'
              AND is_confirmed=1
            GROUP BY hour
            ORDER BY hour
            """
        ).fetchall()

        return jsonify({

            "scope": "library-wide",

            "total_events": total_events,

            "noise_events": noise_events,

            "active_alerts": active_alerts,

            "unread_notifications": unread_notifications,

            "latest_environment": (
                row_to_dict(latest_environment) or {}
            ),

            "latest_occupancy": (
                row_to_dict(latest_occupancy) or {}
            ),

            "noise_by_hour": [
                dict(row) for row in by_hour_rows
            ]

        })

    finally:
        connection.close()


@app.get("/api/reports/export")
def export_report():

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "event_id",
        "scope",
        "classification",
        "confidence",
        "noise_score",
        "rms_value",
        "duration_seconds",
        "severity",
        "status",
        "is_confirmed",
        "message",
        "microphone_id",
        "created_at"
    ])

    connection = get_db()

    try:

        rows = connection.execute(
            """
            SELECT *
            FROM noise_events
            ORDER BY id DESC
            """
        ).fetchall()

        for row in rows:

            writer.writerow([
                row["id"],
                "Library-wide",
                row["classification"],
                row["confidence"],
                row["noise_score"],
                row["rms_value"],
                row["duration_seconds"],
                row["severity"],
                row["status"],
                row["is_confirmed"],
                row["message"],
                row["microphone_id"],
                row["created_at"]
            ])

    finally:
        connection.close()

    memory_file = io.BytesIO(
        output.getvalue().encode("utf-8-sig")
    )

    memory_file.seek(0)

    return send_file(
        memory_file,
        mimetype="text/csv",
        as_attachment=True,
        download_name="librasense_library_report.csv"
    )

# 17. DASHBOARD ROUTES

def serve_dashboard():

    """
    Serve dashboard.html from the same folder as backend.py.
    """

    logger.info(
        "Dashboard requested. Expected path: %s",
        DASHBOARD_PATH
    )

    if not DASHBOARD_PATH.is_file():

        logger.error(
            "Dashboard file not found: %s",
            DASHBOARD_PATH
        )

        return jsonify({

            "success": False,

            "error": "dashboard.html was not found.",

            "expected_path": str(DASHBOARD_PATH),

            "project_folder": str(BASE_DIR),

            "files_in_project_folder": [
                item.name
                for item in BASE_DIR.iterdir()
                if item.is_file()
            ]

        }), 404

    try:

        return send_file(
            str(DASHBOARD_PATH),
            mimetype="text/html",
            conditional=True
        )

    except Exception:

        logger.exception(
            "Could not serve dashboard.html."
        )

        return jsonify({

            "success": False,

            "error": "Could not open dashboard.html.",

            "dashboard_path": str(DASHBOARD_PATH)

        }), 500


@app.route("/", methods=["GET"])
def dashboard():

    return serve_dashboard()


@app.route("/dashboard", methods=["GET"])
def dashboard_page():

    return serve_dashboard()


@app.route("/dashboard.html", methods=["GET"])
def dashboard_html():

    return serve_dashboard()

# 18. HEALTH AND DIAGNOSTICS

@app.get("/api/health")
def health():

    return jsonify({

        "status": "online",

        "model_loaded": audio_model is not None,

        "model_error": model_load_error,

        "model_classes": (
            [str(value) for value in audio_model.classes_]
            if (
                audio_model is not None
                and hasattr(audio_model, "classes_")
            )
            else None
        ),

        "model_expected_features": getattr(
            audio_model,
            "n_features_in_",
            None
        ),

        "expected_feature_count": 40,

        "class_mapping": {
            "0": "Normal",
            "1": "Noise"
        },

        "noise_scope": "library-wide",

        "notification_delivery": "in-site",

        "measurement_interval_seconds": (
            MEASUREMENT_INTERVAL_SECONDS
        ),

        "repeat_alert_interval_seconds": (
            REPEAT_ALERT_INTERVAL_SECONDS
        ),

        "noise_state": get_noise_state_snapshot(),

        "database": str(DATABASE_PATH),

        "dashboard": str(DASHBOARD_PATH),

        "dashboard_exists": DASHBOARD_PATH.is_file(),

        "timestamp": utc_now()

    })


@app.get("/api/debug/routes")
def debug_routes():

    routes = []

    for rule in app.url_map.iter_rules():

        routes.append({

            "rule": str(rule),

            "methods": sorted([
                method
                for method in rule.methods
                if method not in {"HEAD", "OPTIONS"}
            ])

        })

    return jsonify({

        "success": True,

        "project_folder": str(BASE_DIR),

        "dashboard_path": str(DASHBOARD_PATH),

        "dashboard_exists": DASHBOARD_PATH.is_file(),

        "database_path": str(DATABASE_PATH),

        "database_exists": DATABASE_PATH.is_file(),

        "model_path": str(MODEL_PATH),

        "model_exists": MODEL_PATH.is_file(),

        "registered_routes": sorted(
            routes,
            key=lambda item: item["rule"]
        )

    })


@app.get("/api")
def api_index():

    return jsonify({

        "name": "LibraSense API",

        "status": "online",

        "scope": "library-wide",

        "dashboard": "/",

        "dashboard_alternative": "/dashboard",

        "dashboard_html": "/dashboard.html",

        "health": "/api/health",

        "debug": "/api/debug/routes",

        "notifications": "/api/notifications",

        "noise_monitor": "/api/noise-monitor/status"

    })

# 19. ERROR HANDLERS

@app.errorhandler(404)
def not_found(_error):

    return jsonify({

        "success": False,

        "error": "Endpoint not found.",

        "requested_path": request.path

    }), 404


@app.errorhandler(413)
def file_too_large(_error):

    return json_error(
        "Uploaded file is too large. Maximum size is 20 MB.",
        413
    )


@app.errorhandler(500)
def internal_error(_error):

    logger.exception(
        "Internal server error."
    )

    return jsonify({

        "success": False,

        "error": "Internal server error."

    }), 500

# 20. STARTUP INFORMATION

def print_startup_information():

    print("\n" + "=" * 60)

    print("LIBRASENSE - LIBRARY-WIDE BACKEND")

    print("=" * 60)

    print(f"Project folder : {BASE_DIR}")

    print(f"Database       : {DATABASE_PATH}")

    print(
        "AI model       : "
        + (
            "Loaded"
            if audio_model is not None
            else "Not loaded"
        )
    )

    if model_load_error:

        print(
            f"Model note     : {model_load_error}"
        )

    print(
        "Feature count  : 40 "
        "(20 MFCC means + 20 MFCC standard deviations)"
    )

    print(
        "Class mapping  : 0 = Normal | 1 = Noise"
    )

    print(
        "Noise scope    : Entire library"
    )

    print(
        "Confirmation   : 2 consecutive Noise readings"
    )

    print(
        "Measurement    : Expected every 40 seconds"
    )

    print(
        "Repeat alert   : Every 180 seconds during continuing Noise"
    )

    print(
        "Notifications  : In-site only"
    )

    print(
        "Firebase       : "
        + (
            "configured"
            if firebase_sync.is_configured()
            else "not configured (SQLite only)"
        )
    )

    print(
        "Actuators      : Queue only; no hardware worker connected"
    )

    print(
        "Dashboard      : http://127.0.0.1:5000/"
    )

    print(
        "Dashboard alt  : http://127.0.0.1:5000/dashboard"
    )

    print(
        "Health check   : http://127.0.0.1:5000/api/health"
    )

    print(
        "Diagnostics    : http://127.0.0.1:5000/api/debug/routes"
    )

    print(
        "Noise status   : http://127.0.0.1:5000/api/noise-monitor/status"
    )

    print("=" * 60 + "\n")

# 21. RUN SERVER

if __name__ == "__main__":

    firebase_sync.configure()

    init_database()

    load_model()

    print_startup_information()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True
    )