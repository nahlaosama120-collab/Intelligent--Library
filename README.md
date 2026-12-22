# LibraSense - final files

Everything here is the current, working version. Copy the whole folder to the Raspberry Pi.

| File | What it is | Changed? |
|---|---|---|
| backend.py | Flask backend, AI model, SQLite, Firebase sync | yes |
| firebase_sync.py | new module, must sit next to backend.py | new |
| dashboard.html | the website dashboard | yes |
| pi_node.py | the Raspberry Pi script (sensors + mic) | yes |
| library_audio_model.joblib | the trained Random Forest model | unchanged |
| requirements.txt | packages for the Raspberry Pi | yes |
| requirements-backend.txt | packages for the backend machine | new |
| firebase_config.json | Firebase database URL | new |
| WIRING.md | pin map and microphone setup | new |
| SETUP.md | how to set up Firebase | new |
| RUN.md | how to run the whole system | new |

## What changed in the code

1. **dashboard.html** - the reports URL was broken (64 spaces inside the string), which made the page say "Backend Offline" and show zeros even when the backend was healthy.
2. **backend.py** - the noise settings page kept showing defaults instead of the saved values.
3. **pi_node.py** - the LED pin moved from GPIO22 to GPIO23 to match the wiring, and a full pin table was added at the top.
4. **Light removed** - BH1750, lux and every light reading are gone from all three files. The LED actuator stays.
5. **Humidity removed** - from all three files.
6. **pi_node.py** - now posts environment, occupancy and microphone heartbeat to the backend, so those dashboard pages have data.
7. **Firebase** - backend.py mirrors readings, occupancy, alerts and notifications to Realtime Database. It stays off until firebase_config.json has a real URL.

## Quick start

See RUN.md. Short version, on the Raspberry Pi:

```bash
cd ~/libra
source ~/venv/bin/activate
python3 backend.py        # terminal 1
python3 pi_node.py        # terminal 2
```

Dashboard: http://192.168.8.36:5000
