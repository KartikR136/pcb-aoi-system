/*
  AOI reject controller  -  Arduino Uno / Nano (ATmega328P)

  Talks to the Raspberry Pi over USB serial, 115200 baud, newline-terminated ASCII:

      Pi sends   Arduino replies   Action
      "?"        "READY"           handshake
      "R"        "ACK R"           REJECT: buzzer + servo swings to the reject position, then returns home
      "P"        "ACK P"           PASS:   green LED flashes
      "H"        "ACK H"           servo to home position
      (while a reject cycle is still running, "R" is answered with "BUSY")

  The ACK is sent as soon as the command is received, BEFORE the servo has finished moving, so the Pi
  can measure communication latency separately from mechanical travel time. The servo and buzzer are
  driven by a non-blocking state machine (no delay()), so the board keeps listening while it moves.

  Wiring (see README):
      SG90 servo   signal -> D9      power -> 5 V (use an EXTERNAL 5 V supply if the servo jitters), GND common
      Active buzzer (+)   -> D8  via the board pin (or a transistor if the buzzer draws > 20 mA), (-) -> GND
      Green LED    D7 -> 330 ohm -> LED -> GND
      Red LED      D6 -> 330 ohm -> LED -> GND

  ESP32 / Raspberry Pi Pico users: install the "ESP32Servo" library (ESP32) or use the Pico core's Servo
  library, then change the pin numbers below. The protocol part is identical.
*/
#include <Servo.h>

// ---- pins ----------------------------------------------------------------------------
const uint8_t PIN_SERVO  = 9;
const uint8_t PIN_BUZZER = 8;
const uint8_t PIN_GREEN  = 7;
const uint8_t PIN_RED    = 6;

// ---- tune these on your mechanism ------------------------------------------------------
const int      HOME_ANGLE    = 20;     // degrees, resting position (arm clear of the board)
const int      REJECT_ANGLE  = 110;    // degrees, position that pushes the board into the reject bin
const uint16_t BUZZ_MS       = 600;    // buzzer on-time for a reject
const uint16_t SWING_MS      = 450;    // time allowed for the arm to reach REJECT_ANGLE
const uint16_t HOLD_MS       = 250;    // time held at REJECT_ANGLE
const uint16_t RETURN_MS     = 450;    // time allowed to come back home before another reject is accepted
const uint16_t PASS_LED_MS   = 300;
const uint16_t RED_LED_MS    = 1500;

// ---- state ---------------------------------------------------------------------------
enum State : uint8_t { IDLE, SWINGING, HOLDING, RETURNING };
State state = IDLE;
unsigned long tState = 0;          // when the current state began
unsigned long tBuzzOff = 0, tGreenOff = 0, tRedOff = 0;
bool buzzOn = false, greenOn = false, redOn = false;

Servo arm;
char   lineBuf[16];
uint8_t lineLen = 0;

void setState(State s) { state = s; tState = millis(); }

void startReject() {
  digitalWrite(PIN_BUZZER, HIGH); buzzOn = true;  tBuzzOff = millis() + BUZZ_MS;
  digitalWrite(PIN_RED, HIGH);    redOn = true;   tRedOff  = millis() + RED_LED_MS;
  arm.write(REJECT_ANGLE);
  setState(SWINGING);
}

void handleCommand(char c) {
  switch (c) {
    case '?':
      Serial.println(F("READY"));
      break;
    case 'R':
      if (state != IDLE) { Serial.println(F("BUSY")); break; }
      Serial.println(F("ACK R"));          // acknowledge first, then move
      startReject();
      break;
    case 'P':
      Serial.println(F("ACK P"));
      digitalWrite(PIN_GREEN, HIGH); greenOn = true; tGreenOff = millis() + PASS_LED_MS;
      break;
    case 'H':
      Serial.println(F("ACK H"));
      arm.write(HOME_ANGLE);
      setState(RETURNING);
      break;
    default:
      Serial.println(F("ERR"));
  }
}

void setup() {
  pinMode(PIN_BUZZER, OUTPUT); digitalWrite(PIN_BUZZER, LOW);
  pinMode(PIN_GREEN,  OUTPUT); digitalWrite(PIN_GREEN,  LOW);
  pinMode(PIN_RED,    OUTPUT); digitalWrite(PIN_RED,    LOW);
  arm.attach(PIN_SERVO);
  arm.write(HOME_ANGLE);
  Serial.begin(115200);
  // brief self-test beep so you know the firmware is running
  digitalWrite(PIN_BUZZER, HIGH); delay(60); digitalWrite(PIN_BUZZER, LOW);
  Serial.println(F("READY"));
}

void loop() {
  // ---- serial input (one command per line; \r and \n both end a line) ----
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (lineLen > 0) { handleCommand(lineBuf[0]); lineLen = 0; }
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = ch;
      lineBuf[lineLen] = 0;
    }
  }

  unsigned long now = millis();

  // ---- reject sequence ----
  switch (state) {
    case SWINGING:  if (now - tState >= SWING_MS) setState(HOLDING); break;
    case HOLDING:   if (now - tState >= HOLD_MS)  { arm.write(HOME_ANGLE); setState(RETURNING); } break;
    case RETURNING: if (now - tState >= RETURN_MS) setState(IDLE); break;
    default: break;
  }

  // ---- timed outputs ----
  if (buzzOn  && (long)(now - tBuzzOff)  >= 0) { digitalWrite(PIN_BUZZER, LOW); buzzOn  = false; }
  if (greenOn && (long)(now - tGreenOff) >= 0) { digitalWrite(PIN_GREEN,  LOW); greenOn = false; }
  if (redOn   && (long)(now - tRedOff)   >= 0) { digitalWrite(PIN_RED,    LOW); redOn   = false; }
}
