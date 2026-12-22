"""
LibraSense / Firebase Realtime Database mirror.

Every environment reading, occupancy change and confirmed noise alert the
backend stores in SQLite is also copied to Firebase Realtime Database, so
the website can read the same data from the cloud.

Design rules:

    - SQLite stays the source of truth. Firebase is a mirror.
    - No SDK, no service-account file. Only the REST API and the
      database URL, so the Raspberry Pi install stays light.
    - Nothing here ever blocks or fails a Flask request. Writes are
      queued and sent from one background thread, and every failure is
      logged and swallowed.
    - Unconfigured means completely silent: the backend runs exactly as
      it did before, on SQLite only.

Configuration, in one place. Either environment variables:

    FIREBASE_DATABASE_URL   https://<project>-default-rtdb.firebaseio.com
    FIREBASE_AUTH_SECRET    optional legacy database secret

or a file named firebase_config.json next to backend.py:

    {
        "database_url": "https://<project>-default-rtdb.firebaseio.com",
        "auth_secret": ""
    }

Environment variables win over the file. See SETUP.md.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time

from pathlib import Path

try:

    import requests

except Exception:  # pragma: no cover - only when the package is missing

    requests = None

logger = logging.getLogger("librasense.firebase")

BASE_DIR = Path(__file__).resolve().parent

CONFIG_PATH = BASE_DIR / "firebase_config.json"

DATABASE_URL_ENV = "FIREBASE_DATABASE_URL"
AUTH_SECRET_ENV = "FIREBASE_AUTH_SECRET"

REQUEST_TIMEOUT = 5

QUEUE_MAX_SIZE = 500

# Characters that are not allowed in a Realtime Database key.
_KEY_TRANSLATION = str.maketrans(
    {
        ".": "_",
        "#": "_",
        "$": "_",
        "[": "_",
        "]": "_",
        "/": "_",
        ":": "-",
    }
)

_lock = threading.Lock()

_queue: "queue.Queue[dict]" = queue.Queue(maxsize=QUEUE_MAX_SIZE)

_worker: threading.Thread | None = None

_database_url: str | None = None

_auth_secret: str | None = None

_enabled = False

_configured = False

_dropped = 0


def _read_config_file(path: Path) -> dict:

    if not path.is_file():

        return {}

    try:

        data = json.loads(path.read_text(encoding="utf-8"))

        return data if isinstance(data, dict) else {}

    except Exception:

        logger.warning(
            "Could not read %s; Firebase stays off.",
            path,
            exc_info=True
        )

        return {}


def configure(config_path: str | Path | None = None) -> bool:

    """
    Read the configuration and start the sender thread.

    Safe to call more than once. Returns True when Firebase is enabled.
    Never raises.
    """

    global _database_url, _auth_secret, _enabled, _configured

    try:

        path = Path(config_path) if config_path else CONFIG_PATH

        settings = _read_config_file(path)

        url = (
            os.environ.get(DATABASE_URL_ENV)
            or settings.get("database_url")
            or ""
        )

        secret = (
            os.environ.get(AUTH_SECRET_ENV)
            or settings.get("auth_secret")
            or ""
        )

        url = str(url).strip().rstrip("/")

        with _lock:

            _database_url = url or None
            _auth_secret = str(secret).strip() or None
            _enabled = bool(_database_url)
            _configured = True

        if _enabled and requests is None:

            logger.warning(
                "Firebase sync disabled: the requests package is not "
                "installed. Run: pip install requests"
            )

            _enabled = False

    except Exception:

        logger.warning(
            "Firebase configuration failed; running on SQLite only.",
            exc_info=True
        )

        with _lock:

            _enabled = False
            _configured = True

    if _enabled:

        logger.info(
            "Firebase sync enabled: %s",
            _database_url
        )

        _ensure_worker()

        return True

    logger.info(
        "Firebase sync disabled: set %s or add %s next to backend.py. "
        "Running on SQLite only.",
        DATABASE_URL_ENV,
        CONFIG_PATH.name
    )

    return False


def is_configured() -> bool:

    return _enabled


def _ensure_worker() -> None:

    global _worker

    if _worker is not None:

        return

    with _lock:

        if _worker is not None:

            return

        _worker = threading.Thread(
            target=_worker_loop,
            name="firebase-sync",
            daemon=True
        )

        _worker.start()


def _key(value) -> str:

    text = str(value if value is not None else "unknown")

    return text.translate(_KEY_TRANSLATION) or "unknown"


def _enqueue(path: str, payload: dict) -> bool:

    """
    Queue one write. Returns False when it was dropped.

    Never raises and never blocks on the network.
    """

    global _dropped

    try:

        if not _configured:

            configure()

        if not _enabled:

            return False

        _ensure_worker()

        _queue.put_nowait(
            {
                "path": path,
                "payload": payload
            }
        )

        return True

    except queue.Full:

        _dropped += 1

        if _dropped == 1 or _dropped % 100 == 0:

            logger.warning(
                "Firebase queue is full; dropped %s update(s) so far.",
                _dropped
            )

        return False

    except Exception:

        logger.warning(
            "Could not queue a Firebase update for %s.",
            path,
            exc_info=True
        )

        return False


def _worker_loop() -> None:

    while True:

        job = _queue.get()

        try:

            _send(job["path"], job["payload"])

        except Exception:

            logger.warning(
                "Firebase write failed for %s.",
                job.get("path"),
                exc_info=True
            )

        finally:

            _queue.task_done()


def _send(path: str, payload: dict) -> None:

    url = "%s/%s.json" % (
        _database_url,
        path.lstrip("/")
    )

    params = None

    if _auth_secret:

        params = {"auth": _auth_secret}

    try:

        response = requests.put(
            url,
            json=payload,
            params=params,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

    except requests.exceptions.RequestException as exc:

        logger.warning(
            "Firebase write failed (%s): %s",
            path,
            exc
        )

    except Exception:

        logger.warning(
            "Firebase write failed (%s).",
            path,
            exc_info=True
        )


def flush(timeout: float = 5.0) -> bool:

    """
    Wait for queued writes to be sent. Used by tests and shutdown.
    """

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if _queue.unfinished_tasks == 0:

            return True

        time.sleep(0.05)

    return _queue.unfinished_tasks == 0


def mirror_environment(record: dict) -> bool:

    return _enqueue(
        "library/readings/%s" % _key(record.get("created_at")),
        record
    )


def mirror_occupancy(record: dict) -> bool:

    return _enqueue(
        "library/occupancy",
        record
    )


def mirror_alert(record: dict) -> bool:

    return _enqueue(
        "library/alerts/%s" % _key(record.get("id")),
        record
    )


def mirror_notification(record: dict) -> bool:

    return _enqueue(
        "library/notifications/%s" % _key(record.get("id")),
        record
    )
