# LibraSense - pin map

GPIO numbers are BCM (what RPi.GPIO uses). "Physical" is the number printed on the 40-pin header.

| Component | Signal | Physical pin | BCM GPIO | In the code |
|---|---|---|---|---|
| INMP441 mic | L/R | 14 (GND) | - | left channel |
| INMP441 mic | WS | 35 | GPIO19 | I2S_LRCLK_GPIO |
| INMP441 mic | SCK | 12 | GPIO18 | I2S_BCLK_GPIO |
| INMP441 mic | SD | 38 | GPIO20 | I2S_DIN_GPIO |
| BME680 | SDA | 3 | GPIO2 | board.SDA |
| BME680 | SCL | 5 | GPIO3 | board.SCL |
| CCS811 | SDA | 3 | GPIO2 | board.SDA |
| CCS811 | SCL | 5 | GPIO3 | board.SCL |
| CCS811 | WAK | 9 (GND) | - | always awake |
| PIR | OUT | 11 | GPIO17 | PIN_PIR |
| Servo (window) | SIG | 32 | GPIO12 | PIN_SERVO_WINDOW |
| Fan relay | IN | 13 | GPIO27 | PIN_RELAY_FAN |
| LED | + | 16 | GPIO23 | PIN_LIGHT_LED |

No light sensor. The BH1750 was removed from the code: no import, no lux reading, no lux settings, no BH1750 entry in sensor health. The LED now follows occupancy - on while someone is in the library, off when it is empty.

## Microphone: the three I2S pins are not set in Python

The I2S peripheral owns GPIO18/19/20. Python cannot move them; the pins are assigned by a device-tree overlay, and then the mic shows up as a normal ALSA sound card that `sounddevice` records from.

Add these lines to `/boot/firmware/config.txt` (on older images: `/boot/config.txt`) and reboot:

```
dtparam=i2s=on
dtoverlay=googlevoicehat-soundcard
```

Then check the card is there:

```
arecord -l
arecord -D plughw:1,0 -f S32_LE -r 16000 -c 1 -d 5 /tmp/test.wav
aplay /tmp/test.wav
```

And check what `sounddevice` sees:

```
python3 -c "import sounddevice; print(sounddevice.query_devices())"
```

If the I2S mic is not the default input, put its card number in `CONFIG["audio_device"]`, for example `"audio_device": 1`.
