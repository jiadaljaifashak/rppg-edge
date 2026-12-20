// I2C scanner for the rPPG-Edge sensor wiring (ESP32-C3 SuperMini).
//
// Board: "ESP32C3 Dev Module", USB CDC On Boot: Enabled, 115200 baud.
// Wiring: MAX30102 VIN -> 3V3, GND -> GND, SDA -> GPIO6, SCL -> GPIO7.
// Expected result: one device at 0x57 (MAX30102). Rescans every 3 s, so you can
// re-seat a wire and watch the result change.

#include <Wire.h>

constexpr int PIN_SDA = 6;
constexpr int PIN_SCL = 7;
constexpr uint8_t MAX30102_ADDR = 0x57;
constexpr uint8_t REG_PART_ID = 0xFF;  // reads 0x15 on a MAX30102/MAX30105

int readRegister(uint8_t addr, uint8_t reg) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom(addr, (uint8_t)1) != 1) return -1;
  return Wire.read();
}

void scan() {
  int found = 0;
  bool sawMax = false;
  Serial.println("Scanning I2C bus (SDA=GPIO6, SCL=GPIO7)...");
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  device at 0x%02X\n", addr);
      found++;
      if (addr == MAX30102_ADDR) sawMax = true;
    }
  }
  if (found == 0) {
    Serial.println("  no devices found - check wiring, solder joints and power (VIN->3V3).");
  }
  if (sawMax) {
    int id = readRegister(MAX30102_ADDR, REG_PART_ID);
    Serial.printf("  MAX30102 part ID register = 0x%02X (%s)\n", id,
                  id == 0x15 ? "OK" : "unexpected");
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 4000) {
  }
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);
}

// If nothing answers on the intended pins, also try SDA/SCL swapped: a swapped pair
// is the most common wiring slip, and this tells us without rewiring.
void scanSwapped() {
  Wire.end();
  Wire.begin(PIN_SCL, PIN_SDA);
  int found = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  [SWAPPED] device at 0x%02X - SDA and SCL wires are swapped!\n", addr);
      found++;
    }
  }
  if (found == 0) Serial.println("  [SWAPPED] nothing either.");
  Serial.println();
  Wire.end();
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);
}

// Wiring check: with the weak internal pull-DOWN on, a pin reads HIGH only if a wire
// connects it to the sensor's pull-up resistor. A pin that reads LOW is not reaching
// the sensor (wrong breadboard row, loose jumper).
void lineCheck() {
  Wire.end();
  for (int pin : {PIN_SDA, PIN_SCL}) {
    pinMode(pin, INPUT_PULLDOWN);
    delay(5);
    Serial.printf("  GPIO%d reads %s\n", pin,
                  digitalRead(pin) ? "HIGH (wire reaches sensor pull-up)"
                                   : "LOW  (NOT connected to the sensor!)");
  }
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);
}

// Probe mode (send 'p'): drive SDA hard LOW and SCL hard HIGH until any key, so the wiring can
// be checked with a voltmeter at the sensor's pins, independent of any pull-up resistors.
// Expected at the sensor: SDA ~0 V, SCL ~3.3 V. SDA still at 3.3 V = SDA wire not connected.
void probeMode() {
  Wire.end();
  pinMode(PIN_SDA, OUTPUT);
  digitalWrite(PIN_SDA, LOW);
  pinMode(PIN_SCL, OUTPUT);
  digitalWrite(PIN_SCL, HIGH);
  Serial.println(">>> PROBE MODE: GPIO6/SDA driven LOW (0 V), GPIO7/SCL driven HIGH.");
  Serial.println("    At the SENSOR pins expect SDA ~0 V and SCL ~3.3 V. Send any key to stop.");
  while (Serial.available()) Serial.read();
  while (!Serial.available()) delay(50);
  while (Serial.available()) Serial.read();
  pinMode(PIN_SDA, INPUT);
  pinMode(PIN_SCL, INPUT);
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);
  Serial.println(">>> probe mode over, scanning again.");
}

// Float mode (send 'f'): release SDA/SCL completely (no ESP32 pull-up or pull-down) until
// any key, so a voltmeter at the sensor shows what the module's own pull-ups do:
// ~3.3 V = pull-ups to 3.3 V (fine), ~1.8 V = pull-ups to 1.8 V (known module defect),
// ~0 V or drifting = no pull-ups fitted.
void floatMode() {
  Wire.end();
  pinMode(PIN_SDA, INPUT);
  pinMode(PIN_SCL, INPUT);
  Serial.println(">>> FLOAT MODE: GPIO6/GPIO7 released. Measure SDA and SCL at the sensor.");
  Serial.println("    Send any key to stop.");
  while (Serial.available()) Serial.read();
  while (!Serial.available()) delay(50);
  while (Serial.available()) Serial.read();
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);
  Serial.println(">>> float mode over, scanning again.");
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 'p') probeMode();
    if (c == 'f') floatMode();
  }
  lineCheck();
  scan();
  scanSwapped();
  delay(3000);
}
