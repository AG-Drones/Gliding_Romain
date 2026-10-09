/*
  ESP32 – 4 Fan PWM Controller
  Each fan has 2 PWM outputs (A/B). 
  Safety rules:
    - Always output a PWM (never 0%)
    - Minimum duty = 10%
    - Maximum duty = 50%
  Serial command format:
      F1 30   -> Fan 1 at 30%
      F4 50   -> Fan 4 at 50%
*/

#include <Arduino.h>

// ====== USER SAFETY LIMITS ======
const float DUTY_MIN = 1.0;   // %
const float DUTY_MAX = 50.0;   // %

// ====== PWM CONFIG ======
const int PWM_FREQ = 25000;    // 25 kHz required by SanAce fans
const int PWM_RES  = 10;       // 10-bit resolution (0-1023)

// ====== PIN MAP (ADJUST TO YOUR PCB) ======
// Example assignment — change to match your wiring
const int FAN1_A = 19;
const int FAN1_B = 5;

const int FAN2_A = 16;
const int FAN2_B = 15;

const int FAN3_A = 32;
const int FAN3_B = 25;

const int FAN4_A = 27;
const int FAN4_B = 12;

// PWM channels (ESP32 needs unique channels)
/*
const int CH1A = 0, CH1B = 1;
const int CH2A = 2, CH2B = 3;
const int CH3A = 4, CH3B = 5;
const int CH4A = 6, CH4B = 7;
*/
#define CH1A FAN1_A
#define CH1B FAN1_B
#define CH2A FAN2_A
#define CH2B FAN2_B
#define CH3A FAN3_A
#define CH3B FAN3_B
#define CH4A FAN4_A
#define CH4B FAN4_B

// ====== Set PWM duty (percentage) ======
void setFanDuty(int channelA, int channelB, float duty_percent) {
  // clamp to safety range
  if (duty_percent < DUTY_MIN) duty_percent = DUTY_MIN;
  if (duty_percent > DUTY_MAX) duty_percent = DUTY_MAX;

  int duty_raw = (int)( (duty_percent / 100.0) * ((1 << PWM_RES) - 1) );

  ledcWrite(channelA, duty_raw);
  ledcWrite(channelB, duty_raw);
}

void setup() {
  Serial.begin(115200);
  delay(500);

  Serial.println("4-Fan PWM Controller Started");

  // Attach GPIOs with PWM (replaces setup + attachPin)
  ledcAttach(FAN1_A, PWM_FREQ, PWM_RES);
  ledcAttach(FAN1_B, PWM_FREQ, PWM_RES);
  ledcAttach(FAN2_A, PWM_FREQ, PWM_RES);
  ledcAttach(FAN2_B, PWM_FREQ, PWM_RES);
  ledcAttach(FAN3_A, PWM_FREQ, PWM_RES);
  ledcAttach(FAN3_B, PWM_FREQ, PWM_RES);
  ledcAttach(FAN4_A, PWM_FREQ, PWM_RES);
  ledcAttach(FAN4_B, PWM_FREQ, PWM_RES);

  // Safety startup: minimum duty to ALL fans
  setFanDuty(CH1A, CH1B, DUTY_MIN);
  setFanDuty(CH2A, CH2B, DUTY_MIN);
  setFanDuty(CH3A, CH3B, DUTY_MIN);
  setFanDuty(CH4A, CH4B, DUTY_MIN);

  Serial.println("Fans initialized at minimum PWM (safety).");
}

void loop() {
  // Listen for serial commands
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd.length() < 3) return;

    char fanID = cmd.charAt(1);   // e.g. "F1 20" -> '1'
    int duty = cmd.substring(3).toInt();

    switch (fanID) {
      case '1': setFanDuty(CH1A, CH1B, duty); break;
      case '2': setFanDuty(CH2A, CH2B, duty); break;
      case '3': setFanDuty(CH3A, CH3B, duty); break;
      case '4': setFanDuty(CH4A, CH4B, duty); break;
      case '5': 
        setFanDuty(CH1A, CH1B, duty);
        setFanDuty(CH2A, CH2B, duty);
        setFanDuty(CH3A, CH3B, duty);
        setFanDuty(CH4A, CH4B, duty); break;
      default:
        Serial.println("Invalid fan ID (use F1..F4)");
    }
  }
}
