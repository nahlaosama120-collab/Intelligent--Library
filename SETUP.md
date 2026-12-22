# Connecting LibraSense to Firebase

LibraSense stores everything in SQLite on the machine that runs `backend.py`.
This adds a second copy in **Firebase Realtime Database**, so the website can
read the same readings from the cloud.

Two rules to keep in mind:

- **SQLite is still the source of truth.** The dashboard reads the Flask
  backend exactly as before. Firebase is a mirror that gets a copy.
- **Nothing breaks if Firebase is not set up.** With no configuration the
  backend starts, logs one line, and runs on SQLite only.

Before you start: the backend now needs the `requests` package. It is already
listed for the Raspberry Pi; if your backend environment does not have it, run
`pip install requests`.

---

## 1. Create the Firebase project

1. Go to <https://console.firebase.google.com> and sign in with a Google account.
2. Click **Add project** (or **Create a project**).
3. Give it a name, for example `librasense`.
4. Google Analytics is not needed for this project. You can turn it off.
5. Click **Create project** and wait for it to finish.

## 2. Create the Realtime Database

This project uses **Realtime Database**, not Firestore. They are two different
products and the code only works with Realtime Database.

1. In the left menu choose **Build**, then **Realtime Database**.
2. Click **Create Database**.
3. Pick a location close to you. This cannot be changed later.
4. Choose **Start in test mode**, then **Enable**.

Test mode allows read and write for 30 days. Step 5 covers the rules properly.

## 3. Copy the database URL

At the top of the Realtime Database page you will see the URL, above the data
tree. It looks like one of these:

```
https://librasense-default-rtdb.firebaseio.com
https://librasense-default-rtdb.europe-west1.firebasedatabase.app
```

Copy it exactly, with `https://` and no trailing slash.

## 4. Put the URL in the config

Create a file named `firebase_config.json` **in the same folder as
`backend.py`**:

```json
{
    "database_url": "https://librasense-default-rtdb.firebaseio.com",
    "auth_secret": ""
}
```

Leave `auth_secret` empty unless you use step 6.

You can use an environment variable instead, which wins over the file:

```bash
export FIREBASE_DATABASE_URL="https://librasense-default-rtdb.firebaseio.com"
```

## 5. Set the rules

In the Realtime Database page open the **Rules** tab.

For a class demo on a fresh project, this is the simplest rule set:

```json
{
  "rules": {
    ".read": true,
    ".write": true
  }
}
```

Click **Publish**.

**Read this before you use it:** those rules let anyone who knows the URL read
and write your database. That is acceptable for a demo with test data, and it
is not acceptable for real personal data. If you want to close it down, either
use step 6, or restrict writes to a specific tree and keep the URL private:

```json
{
  "rules": {
    "library": {
      ".read": true,
      ".write": "auth != null"
    }
  }
}
```

The backend only ever writes under `/library`, so the second rule set works
once you have set an auth secret.

## 6. Optional: auth secret

If your rules require authentication, Firebase Realtime Database still accepts
the legacy **database secret**:

1. Open **Project settings** (gear icon), then **Service accounts**.
2. Scroll to **Database secrets** and click **Show** / **Generate**.
3. Copy the value into `auth_secret` in `firebase_config.json`, or into the
   `FIREBASE_AUTH_SECRET` environment variable.

Keep that secret out of GitHub. It is a password for your whole database.

## 7. Start the backend and check the log

```bash
python3 backend.py
```

You should see one of these lines in the startup banner:

```
Firebase       : configured
```

or, if something is missing:

```
Firebase       : not configured (SQLite only)
```

The logger also prints `Firebase sync enabled: <url>` when it is working, and
`Firebase sync disabled: ...` when it is not.

## 8. Confirm data is arriving

1. Open the **Realtime Database** page in the console.
2. Let the Pi send a reading, or post one by hand:

   ```bash
   curl -X POST http://127.0.0.1:5000/api/environment \
        -H "Content-Type: application/json" \
        -d '{"temperature": 24.6, "co2": 700, "data_source": "real"}'
   ```

3. The data tree should show `library` within a second or two. Click into it.

---

## What gets written

| Path | When | Contents |
| --- | --- | --- |
| `/library/readings/<timestamp>` | every environment reading | `id`, `temperature`, `co2`, `data_source`, `created_at` |
| `/library/occupancy` | every occupancy reading | `id`, `occupied`, `people_count`, `data_source`, `created_at` (latest only, overwritten each time) |
| `/library/alerts/<event id>` | a noise event is confirmed | the confirmed noise event: `id`, `classification`, `confidence`, `noise_score`, `rms_value`, `duration_seconds`, `severity`, `status`, `message`, `microphone_id`, `is_confirmed`, `created_at` |
| `/library/notifications/<notification id>` | a noise alert creates a notification | `id`, `event_id`, `title`, `message`, `notification_type`, `status`, `created_at` |

Colons in the timestamp are replaced with `-` because Realtime Database keys
cannot contain `.`, `#`, `$`, `[`, `]` or `/`.

## How it behaves when Firebase is down

Writes are queued and sent from one background thread, so a Firebase outage
never slows or fails a request to the backend. If Firebase is unreachable you
will see warnings in the log:

```
Firebase write failed (library/readings/2026-12-22T13-41-35+00-00): ...
```

The backend keeps working and SQLite keeps the data. When Firebase comes back,
new readings flow again. Updates are not retried, and the queue holds at most
500 pending writes, so a long outage drops the oldest ones rather than filling
memory.

---

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `Firebase sync disabled` in the log | `firebase_config.json` is in the same folder as `backend.py`, or `FIREBASE_DATABASE_URL` is exported in the same shell |
| `Firebase sync disabled: the requests package is not installed` | run `pip install requests` in the environment that runs `backend.py` |
| `Firebase write failed (... 404 ...)` | the URL is wrong, or the database was never created |
| `Firebase write failed (... 401 ...)` | rules need auth: set `auth_secret` |
| `Firebase write failed (... 403 ...)` | the rules do not allow writes to `/library` |
| Nothing appears in the console | look at the log first. A failed write always logs a line |
| Backend starts but says `not configured` after editing the file | restart `backend.py`; the config is read at startup |

## Later: hosting the dashboard on Firebase

The dashboard is currently served by Flask at <http://127.0.0.1:5000/>.
Moving it to Firebase Hosting is a separate step: the page would be served by
Firebase, but its `fetch` calls still need a reachable backend URL, so
`backend.py` must be reachable from the internet and `API_BASE` in
`dashboard.html` must point at it. CORS is already enabled on the backend, so
that change is only the base URL. Nothing in this file does that for you.
