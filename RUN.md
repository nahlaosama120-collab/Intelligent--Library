# Running LibraSense

Two machines: the Raspberry Pi (sensors + mic) and the backend (Flask + model + dashboard).
They can be the same machine, but then read the note at the end first.

---

## A. Backend machine first

Files that must sit together in one folder:

```
backend.py
firebase_sync.py
dashboard.html
library_audio_model.joblib
firebase_config.json      (only if you are using Firebase)
```

Then:

```bash
cd ~/libra
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-backend.txt
python backend.py
```

You should see:

```
Firebase sync enabled          <- or "not configured (SQLite only)" if you have no firebase_config.json
Running on http://0.0.0.0:5000
```

Open the dashboard on that machine: http://127.0.0.1:5000

Find the machine's IP so the Pi can reach it:

```bash
hostname -I
```

It prints something like `192.168.1.42`. That number is what the Pi needs next.

---

## B. Raspberry Pi

### 1. System packages

```bash
sudo apt update
sudo apt install -y libportaudio2 i2c-tools python3-venv python3-dev
```

### 2. Enable I2C (the BME680 and CCS811 need it)

```bash
sudo raspi-config
```

Interface Options -> I2C -> Yes, then reboot.

Check the two sensors answer:

```bash
i2cdetect -y 1
```

You should see `77` (BME680) and `5a` (CCS811) in the grid. If the grid is empty, the wiring or I2C is wrong.

### 3. Enable the I2S microphone

```bash
sudo nano /boot/firmware/config.txt
```

Add at the bottom (on older images the file is `/boot/config.txt`):

```
dtparam=i2s=on
dtoverlay=googlevoicehat-soundcard
```

Save, then `sudo reboot`. After the reboot:

```bash
arecord -l
```

You should see a sound card listed. If nothing is listed, the overlay did not load.

### 4. Python packages

```bash
cd ~
python3 -m venv venv
source ~/venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` must include `adafruit-blinka` - that is what provides `board` and `busio`.

### 5. Point the Pi at the backend

Edit `pi_node.py` and change one line near the top:

```python
BACKEND_URL = "http://192.168.1.42:5000"
```

Use the IP that `hostname -I` printed on the backend machine.

### 6. Run it

```bash
source ~/venv/bin/activate
python pi_node.py
```

You should see the sensor readings printing, and every 40 seconds:

```
[AUDIO] Starting 4-second recording...
[AUDIO] Recording completed. Sound level: 58.3 dB
```

---

## C. What you should see on the dashboard

- **Overview** - Backend Online, Total Events going up every 40 seconds
- **Environment** - temperature and CO2 updating every 30 seconds
- **Occupancy** - occupied when the PIR sees movement, empty after 5 minutes of nothing
- **Microphones** - the mic Online, last seen a few seconds ago
- **Audio Analysis / Alerts / Notifications** - rows after a couple of confirmed noise events
- **Firebase console -> Data** - `/library` filling up, if you configured it

---

## D. If it does not work

| Symptom | Cause |
|---|---|
| Dashboard says Backend Offline | the backend is not running, or the browser is on a different machine than the backend |
| Every number stays 0 but backend is up | old dashboard.html still in the folder - use the fixed one, then Ctrl+F5 |
| Pi prints 404 for the audio post | BACKEND_URL points at the wrong machine, or the backend is not on port 5000 |
| `Address already in use` | both `pi_node.py` and `backend.py` running on the same machine on port 5000 |
| `ModuleNotFoundError: board` | `adafruit-blinka` not installed in the active venv |
| Mic records silence | overlay missing, or the ALSA device is not the mic - see WIRING.md |
| Firebase log says disabled | `firebase_config.json` missing or the URL is wrong |

---

## E. If you run everything on the Pi

Then `pi_node.py` and `backend.py` cannot both use port 5000. Two options:

1. Run the backend on your laptop and keep `BACKEND_URL` pointing at the laptop. This is the normal setup and what the poster describes.
2. Run both on the Pi: open `pi_node.py`, find the Flask app at the bottom, and change its port from 5000 to 5001. Nothing else uses it.
