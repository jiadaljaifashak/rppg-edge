// gpio_test.ino - interactive pin check for an ESP32-C3 SuperMini, with a voltmeter.
//
// Arduino IDE settings:
//   Board: "ESP32C3 Dev Module" (or "Nologo ESP32C3 Super Mini")
//   USB CDC On Boot: Enabled          <- required, otherwise the Serial Monitor stays empty
//   Serial Monitor: 115200 baud, line ending "Newline"
//
// Black voltmeter probe on GND for every measurement (DC volts, 20 V range).
// Expected: HIGH = about 3.3 V (3.2-3.35), LOW = about 0 V (< 0.1).
//
// Commands (type in the Serial Monitor, press Enter):
//   n        next pin: drive the next pin HIGH, all others LOW  (start here)
//   p        previous pin
//   g <pin>  go to a specific pin, e.g. "g 4"
//   l        drive the current pin LOW (check it drops to ~0 V)
//   h        drive the current pin HIGH again
//   a        ALL test pins HIGH      z   ALL test pins LOW
//   i        input test: every pin becomes an input with pull-up; touch a pin to GND with a
//            jumper wire and the board reports the change (tests the input side)
//   x        ADC test: prints the voltage read on GPIO0-4 (jumper them to 3V3 or GND)
//   ?        this help
//
// Pins NOT tested: GPIO18/19 (USB data lines - touching them drops the USB connection) and
// GPIO11-17 (internal flash, not on the header). GPIO8 is the onboard blue LED (it lights when
// the pin is LOW). GPIO2, 8 and 9 are strapping pins: fine to test, but don't hold GPIO9 low
// while pressing reset (that is the BOOT button).

#include <Arduino.h>

static const int PINS[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 21};
static const int N_PINS = sizeof(PINS) / sizeof(PINS[0]);
static int idx = -1;  // current pin index, -1 = none yet
static bool inputMode = false;
static int lastLevel[N_PINS];

void allOutputs(int level) {
  for (int k = 0; k < N_PINS; k++) {
    pinMode(PINS[k], OUTPUT);
    digitalWrite(PINS[k], level);
  }
}

void selectPin(int k) {
  inputMode = false;
  idx = (k + N_PINS) % N_PINS;
  allOutputs(LOW);
  digitalWrite(PINS[idx], HIGH);
  Serial.printf("\n>>> GPIO%d is HIGH now (all other test pins LOW).\n", PINS[idx]);
  Serial.printf("    Measure GPIO%d vs GND - expect ~3.3 V. Then type 'l' to check LOW.\n",
                PINS[idx]);
  if (PINS[idx] == 8) Serial.println("    (GPIO8 = onboard LED: it should go OFF now, ON when LOW)");
}

void help() {
  Serial.println("\n=== ESP32-C3 SuperMini GPIO test ===");
  Serial.print("Test pins:");
  for (int k = 0; k < N_PINS; k++) Serial.printf(" %d", PINS[k]);
  Serial.println();
  Serial.println("n next | p prev | g <pin> go | h high | l low | a all high | z all low");
  Serial.println("i input test (jumper pin->GND) | x ADC test GPIO0-4 | ? help");
  Serial.println("Black probe on GND. HIGH ~3.3 V, LOW ~0 V. Start with 'n'.");
}

void startInputTest() {
  inputMode = true;
  for (int k = 0; k < N_PINS; k++) {
    pinMode(PINS[k], INPUT_PULLUP);
    lastLevel[k] = -1;
  }
  Serial.println("\n>>> INPUT TEST: all pins read HIGH via pull-up. Touch each pin to GND with a");
  Serial.println("    jumper wire; you should see 'GPIO<n> -> LOW', then '-> HIGH' when released.");
  Serial.println("    (GPIO9 also goes LOW when you press the BOOT button.) Any command exits.");
}

void adcTest() {
  inputMode = false;
  Serial.println("\n>>> ADC on GPIO0-4 (jumper a pin to 3V3 -> ~3.1-3.3 V, to GND -> ~0 V):");
  for (int p = 0; p <= 4; p++) {
    pinMode(p, INPUT);
    uint32_t mv = analogReadMilliVolts(p);
    Serial.printf("    GPIO%d: %4lu mV\n", p, (unsigned long)mv);
  }
}

void setup() {
  Serial.begin(115200);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 4000) delay(10);  // wait for USB serial (max 4 s)
  allOutputs(LOW);
  help();
}

void loop() {
  if (inputMode) {
    for (int k = 0; k < N_PINS; k++) {
      int v = digitalRead(PINS[k]);
      if (v != lastLevel[k]) {
        if (lastLevel[k] != -1) Serial.printf("    GPIO%d -> %s\n", PINS[k], v ? "HIGH" : "LOW");
        lastLevel[k] = v;
      }
    }
    delay(20);  // debounce
  }
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;
  char c = line.charAt(0);
  switch (c) {
    case 'n': selectPin(idx + 1); break;
    case 'p': selectPin(idx < 0 ? N_PINS - 1 : idx - 1); break;
    case 'g': {
      int pin = line.substring(1).toInt();
      int k = -1;
      for (int j = 0; j < N_PINS; j++) if (PINS[j] == pin) k = j;
      if (k < 0) Serial.printf("GPIO%d is not in the test list\n", pin);
      else selectPin(k);
      break;
    }
    case 'h':
    case 'l':
      if (idx < 0 || inputMode) { Serial.println("Pick a pin first with 'n' or 'g <pin>'"); break; }
      digitalWrite(PINS[idx], c == 'h' ? HIGH : LOW);
      Serial.printf(">>> GPIO%d is %s - expect ~%s V\n", PINS[idx], c == 'h' ? "HIGH" : "LOW",
                    c == 'h' ? "3.3" : "0");
      break;
    case 'a': inputMode = false; allOutputs(HIGH); Serial.println(">>> ALL test pins HIGH (~3.3 V)"); break;
    case 'z': inputMode = false; allOutputs(LOW); Serial.println(">>> ALL test pins LOW (~0 V)"); break;
    case 'i': startInputTest(); break;
    case 'x': adcTest(); break;
    case '?': help(); break;
    default: Serial.printf("Unknown command '%s' - type ? for help\n", line.c_str());
  }
}
