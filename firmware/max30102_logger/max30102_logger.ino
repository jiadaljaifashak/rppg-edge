// MAX30102 fingertip PPG logger with camera sync LED (rPPG-Edge ground truth).
//
// Board: "ESP32C3 Dev Module" (ESP32-C3 SuperMini), USB CDC On Boot: Enabled.
// Library: SparkFun MAX3010x Pulse and Proximity Sensor Library.
// Wiring: MAX30102 VIN -> 3V3, GND -> GND, SDA -> GPIO6, SCL -> GPIO7.
//         Sync LED: GPIO1 -> 220 ohm -> LED anode, LED cathode -> GND.
//         (Moved from the spec's GPIO4: this board's pin-4 header joint is unreliable.)
//
// Serial 115200 baud, newline-terminated ASCII lines:
//   D,<micros>,<ir>,<red>   one sensor sample (100 Hz)
//   S,<micros>,<index>      sync LED switched ON (index counts from 0 across the session)
//   I,<text>                info / errors
// Host commands: 'b' = blink 3 sync flashes (200 ms on / 300 ms off), 'p' = ping,
//                'l' = toggle the LED steady on/off (wiring check, aiming; no S line),
//                'r' / 'w' / 'x' = blue status LED on (logging) / fast blink (warning) / off.
//
// Timestamps: a sample's micros() is when it was read from the FIFO, not when it was
// measured. The FIFO is drained every loop, so the lag is small, but the host should
// treat the 100 Hz sample clock as the timing reference and use micros() only to map
// it to the sync events (align.py does this). micros() wraps after ~71 min; the host
// unwraps it.

#include <Wire.h>

#include "MAX30105.h"

constexpr int PIN_SDA = 6;
constexpr int PIN_SCL = 7;
constexpr int PIN_SYNC_LED = 1;
// Onboard blue LED (active LOW). Used as a status light for the person being recorded, so
// a session can run with the PC monitor off. It sits on the desk, out of the camera frame.
// GPIO8 is a strapping pin, but only its level at reset matters; driving it later is fine.
constexpr int PIN_STATUS_LED = 8;
constexpr uint32_t STATUS_WARN_HALF_US = 100000;  // fast blink: 5 Hz
// Status light: OFF, ON (logging) or WARN (fast blink: finger off the sensor). Declared up
// here because the Arduino builder auto-generates function prototypes that use it.
enum StatusMode { STATUS_OFF, STATUS_ON, STATUS_WARN };

constexpr uint32_t SERIAL_BAUD = 115200;
constexpr uint32_t I2C_HZ = 400000;  // fast mode: FIFO reads keep up easily at 100 Hz

// Sensor settings (spec section 4). LED_POWER is the LED current: 0x1F ~ 6.4 mA. Raise it
// if the IR signal is weak, lower it if the ADC saturates (values near 262143).
constexpr byte LED_POWER = 0x1F;
constexpr byte SAMPLE_AVG = 1;
constexpr byte LED_MODE = 2;  // red + IR
constexpr int SAMPLE_RATE = 100;
constexpr int PULSE_WIDTH = 411;
constexpr int ADC_RANGE = 4096;

constexpr uint32_t SYNC_ON_US = 200000;
constexpr uint32_t SYNC_OFF_US = 300000;
constexpr int SYNC_FLASHES = 3;

MAX30105 sensor;

// Non-blocking blink state machine: the sensor keeps being read while the LED blinks.
int flashesLeft = 0;
bool ledOn = false;
uint32_t nextEdgeUs = 0;
uint32_t syncIndex = 0;

void ledSwitchOn() {
  digitalWrite(PIN_SYNC_LED, HIGH);
  uint32_t t = micros();  // stamp right at the switch-on
  ledOn = true;
  nextEdgeUs = t + SYNC_ON_US;
  Serial.printf("S,%lu,%lu\n", (unsigned long)t, (unsigned long)syncIndex++);
}

void startBlink() {
  if (flashesLeft > 0 || ledOn) {
    Serial.println("I,blink already running");
    return;
  }
  flashesLeft = SYNC_FLASHES;
  ledSwitchOn();
  flashesLeft--;
}

void updateBlink() {
  if (!ledOn && flashesLeft == 0) return;
  uint32_t now = micros();
  if ((int32_t)(now - nextEdgeUs) < 0) return;
  if (ledOn) {
    digitalWrite(PIN_SYNC_LED, LOW);
    ledOn = false;
    nextEdgeUs = now + SYNC_OFF_US;
  } else if (flashesLeft > 0) {
    ledSwitchOn();
    flashesLeft--;
  }
}

StatusMode statusMode = STATUS_OFF;
uint32_t statusNextUs = 0;
bool statusLit = false;

void setStatusLit(bool lit) {
  statusLit = lit;
  digitalWrite(PIN_STATUS_LED, lit ? LOW : HIGH);  // active low
}

void setStatus(StatusMode m) {
  statusMode = m;
  setStatusLit(m != STATUS_OFF);
  statusNextUs = micros() + STATUS_WARN_HALF_US;
}

void updateStatus() {
  if (statusMode != STATUS_WARN) return;
  uint32_t now = micros();
  if ((int32_t)(now - statusNextUs) < 0) return;
  setStatusLit(!statusLit);
  statusNextUs = now + STATUS_WARN_HALF_US;
}

void handleCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'r') {
      setStatus(STATUS_ON);
    } else if (c == 'w') {
      setStatus(STATUS_WARN);
    } else if (c == 'x') {
      setStatus(STATUS_OFF);
    } else if (c == 'b') {
      startBlink();
    } else if (c == 'p') {
      Serial.println("I,pong");
    } else if (c == 'l' && flashesLeft == 0 && !ledOn) {
      // Steady LED toggle for wiring checks and aiming the LED into the camera frame.
      // Not a sync event: no S line is logged.
      bool on = !digitalRead(PIN_SYNC_LED);
      digitalWrite(PIN_SYNC_LED, on ? HIGH : LOW);
      Serial.println(on ? "I,led steady on" : "I,led off");
    }
  }
}

void setup() {
  pinMode(PIN_SYNC_LED, OUTPUT);
  digitalWrite(PIN_SYNC_LED, LOW);
  pinMode(PIN_STATUS_LED, OUTPUT);
  setStatus(STATUS_OFF);
  Serial.begin(SERIAL_BAUD);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {
  }

  Wire.begin(PIN_SDA, PIN_SCL);  // must come before sensor.begin() to keep these pins
  if (!sensor.begin(Wire, I2C_HZ)) {
    while (true) {
      Serial.println("I,ERROR MAX30102 not found - check wiring (SDA=GPIO6, SCL=GPIO7)");
      delay(2000);
    }
  }
  sensor.setup(LED_POWER, SAMPLE_AVG, LED_MODE, SAMPLE_RATE, PULSE_WIDTH, ADC_RANGE);
  Serial.printf("I,ready rate=%d pw=%d adc=%d led=0x%02X\n", SAMPLE_RATE, PULSE_WIDTH,
                ADC_RANGE, LED_POWER);
}

void loop() {
  handleCommands();
  updateStatus();
  updateBlink();
  sensor.check();  // pull all new samples from the sensor FIFO
  while (sensor.available()) {
    Serial.printf("D,%lu,%lu,%lu\n", (unsigned long)micros(),
                  (unsigned long)sensor.getFIFOIR(), (unsigned long)sensor.getFIFORed());
    sensor.nextSample();
  }
}
