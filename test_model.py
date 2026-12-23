import glob
import os
import time

import numpy as np
import librosa
import sounddevice as sd
import joblib

SAMPLE_RATE = 22050
DURATION = 4.0


def find_model():
    for name in ("library_audio_model2.joblib", "library_audio_model.joblib"):
        if os.path.exists(name):
            return name

    matches = sorted(glob.glob("*.joblib"))
    if matches:
        return matches[0]

    raise SystemExit("No .joblib model found in this folder.")


def extract_features(y, sr=SAMPLE_RATE):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    return np.concatenate([mfcc_mean, mfcc_std])


def main():
    path = find_model()
    print("Model: %s" % path)

    model = joblib.load(path)

    device_rate = int(sd.query_devices(kind="input")["default_samplerate"])

    print("Listening on the laptop mic every 4 seconds... (Ctrl+C to stop)")
    print("Recording at %d Hz, model expects %d Hz" % (device_rate, SAMPLE_RATE))
    print("-" * 55)

    try:
        while True:
            audio = sd.rec(
                int(DURATION * device_rate),
                samplerate=device_rate,
                channels=1,
                dtype="float32",
            )
            sd.wait()

            y = audio.flatten()

            if device_rate != SAMPLE_RATE:
                y = librosa.resample(y, orig_sr=device_rate, target_sr=SAMPLE_RATE)

            feats = extract_features(y, SAMPLE_RATE).reshape(1, -1)

            pred = int(model.predict(feats)[0])
            probs = model.predict_proba(feats)[0]

            label = "noise" if pred == 1 else "library_normal"
            conf = probs[pred] * 100

            print("[%s] %-15s confidence: %.1f%%" % (time.strftime("%H:%M:%S"), label, conf))

    except KeyboardInterrupt:
        print("")
        print("Stopped.")


if __name__ == "__main__":
    main()
