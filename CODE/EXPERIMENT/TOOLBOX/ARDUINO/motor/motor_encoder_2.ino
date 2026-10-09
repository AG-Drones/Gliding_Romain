// THIS FILE IS FOR THE MOTOR (excuse the mess; to be refactored)

/* Include the SPI library for the arduino boards */
#include <SPI.h>
#include <SoftwareSerial.h>
 
 
/* Serial rates for UART */
#define BAUDRATE      115200
 
/* SPI commands */
#define AMT22_NOP     0x00 
#define AMT22_ZERO    0x70
#define AMT22_TURNS   0xA0  
 
const bool IS_12_BIT = false; // 14 bits or 12 bits
 
const uint8_t cs_pin = 2;
 
const uint16_t halfRange = 8192;
 
long int DELAY = 5000; //us
 
bool throughSerial = false;

double TOLERANCE = 0.45;
#define RESOLUTION_ENCODER 16383
 
#define RESOLUTION_MOTOR 1600
 
// ARDUINO PINS
#define DIR_PIN 8
#define PULSE_PIN 9
 
 
#define DIR_CLOCKWISE HIGH
#define DIR_ANTICLOCKWISE LOW
 
// Set up communication between arduinos
#define RX_PIN 6
#define TX_PIN 7
SoftwareSerial link(RX_PIN, TX_PIN);
 
 
void setup() {
  pinMode(DIR_PIN, OUTPUT);
  pinMode(PULSE_PIN, OUTPUT);
  digitalWrite(DIR_PIN, DIR_CLOCKWISE);
  pinMode(10, OUTPUT);
  //Set the modes for the SPI CS   
  pinMode(cs_pin, OUTPUT);  
  //Get the CS line high which is the default inactive state   
  digitalWrite(cs_pin, HIGH);      
  //Initialize the UART serial connection for debugging  
  Serial.begin(BAUDRATE);     
 
  // Start arduino - arduino communication
  link.begin(38400);
 
  SPI.setClockDivider(SPI_CLOCK_DIV32); 
  //start SPI bus
  SPI.begin();
 
  // Optional: zero at boot. Handled by the raspberry
  //setZeroSPI();
}
 
/*
void loop() {
    uint16_t pos = decodePosition(readEncoderPosition());
    if (pos != NULL) {
      char* str;
      
      Serial.println(pos);
      //Serial.print("P ");
      //Serial.println(pos);
    } 
    else {
      Serial.println("ERR");
    }
}*/
 

void loop() {
  String cmd = "";
  if (link.available()) {
    cmd = link.readStringUntil('\n');
    throughSerial = false;
  }
  else if (Serial.available()) {
    cmd = Serial.readStringUntil('\n');
    throughSerial = true;
  }
  
  cmd.trim();
  if (cmd.length() == 0) return;
 
  if (cmd == "P") {
    uint16_t pos = decodePosition(readEncoderPosition());
    if (pos != NULL) {
      char* str;
      Serial.print("P ");
      Serial.println(pos);
    }
    else {
      Serial.println("ERR");
    }
  }
  else if (cmd == "H") {
    digitalWrite(cs_pin, HIGH); 
  }
  else if (cmd == "S") {
    //digitalWrite(cs_pin, LOW); 
    setZeroSPI();
    uint16_t pos = decodePosition(readEncoderPosition());
    if (pos != NULL) {
      char* str;
      Serial.print("P ");
      Serial.println(pos);
    } 
    else {
      Serial.println("ERR");
    }
  }
 
  else if(cmd == "clock") {
    one_pulse(DIR_CLOCKWISE);
  }
  else if(cmd == "anti") {
    one_pulse(DIR_ANTICLOCKWISE);
  }
  else {
    //sintax deg:45
    String command = cmd.substring(0, 3);
    if(command == "deg") {
      String str_angle = cmd.substring(4);
      double angle = str_angle.toDouble();
      goto_angle(angle);
      if (!throughSerial) link.println("OK");
      else Serial.println("OK");
    }
    else if(command == "dbt") {
      String str_angle = cmd.substring(4);
      double angle = str_angle.toDouble();
      goto_angle_better(angle);
      if (!throughSerial) link.println("OK");
      else Serial.println("OK");
    }
    else if(command == "deo") {
      String str_angle = cmd.substring(4);
      double angle = str_angle.toDouble();
      goto_angle_OL(angle);
      if (!throughSerial) link.println("OK");
      else Serial.println("OK");
    }
    else if(command == "npc") {
      String str_n = cmd.substring(4);
      int n = str_n.toInt();
      n_pulse(n, DIR_CLOCKWISE);
      if (!throughSerial) link.println("OK");
      else Serial.println("OK");
    }
    else if(command == "npa") {
      String str_n = cmd.substring(4);
      int n = str_n.toInt();
      n_pulse(n, DIR_ANTICLOCKWISE);
      if (!throughSerial) link.println("OK");
      else Serial.println("OK");
    }
    else if(command == "del") {
      /*String str_n = cmd.substring(4);
      int n = str_n.toInt();*/
      DELAY = cmd.substring(4).toInt();
      link.println(DELAY);
      if (!throughSerial) link.println("OK");
      else Serial.println("OK");
    }
    else if(command == "tol") {
      /*String str_n = cmd.substring(4);
      int n = str_n.toInt();*/
      TOLERANCE = cmd.substring(4).toDouble();
      link.println(TOLERANCE);
      if (!throughSerial) link.println("OK");
      else Serial.println("OK");
    }
    else if(command == "rez") {
      setZeroSPI();
      if (!throughSerial) link.println("OK");
      else Serial.println("OK");
    }
    else
      if (!throughSerial) link.println("UNKNOWN");
      else Serial.println("UNKNOWN");
  }
}
 
 
void goto_angle_OL(double angle) {
    double curr_position = byte_to_angle(decodePosition(readEncoderPosition()));
    double error = curr_position - angle;
    double abs_error = fabs(error);
    
    int pulses_to_target = round(abs_error * RESOLUTION_MOTOR / 360);
 
    if(error < 0)
      n_pulse(pulses_to_target, DIR_ANTICLOCKWISE);
    else
      n_pulse(pulses_to_target, DIR_CLOCKWISE);
}
 
void goto_angle(double angle) {
  while(byte_to_angle(decodePosition(readEncoderPosition())) - angle > TOLERANCE) {
    double curr_position = byte_to_angle(decodePosition(readEncoderPosition()));
    if(byte_to_angle(curr_position) == NULL) {
      Serial.println("decode error");
      return;
    }
    double error = curr_position - angle;
    one_pulse(DIR_CLOCKWISE);
  }
 
  while(byte_to_angle(decodePosition(readEncoderPosition())) - angle < TOLERANCE) {
    double curr_position = byte_to_angle(decodePosition(readEncoderPosition()));  
    if(byte_to_angle(curr_position) == NULL) {
      Serial.println("decode error");
      return;
    }
    double error = curr_position - angle;
 
    one_pulse(DIR_ANTICLOCKWISE);
  
  }
}
 
/*
void goto_angle(double angle) {
  while(abs(byte_to_angle(decodePosition(readEncoderPosition())) - angle) > TOLERANCE) {
    double curr_position = byte_to_angle(decodePosition(readEncoderPosition()));
    if(byte_to_angle(curr_position) == NULL) {
      Serial.println("decode error");
      return;
    }
    double error = curr_position - angle;
    Serial.println(curr_position);
 
    if(error < 0)
      one_pulse(DIR_ANTICLOCKWISE);
    else
      one_pulse(DIR_CLOCKWISE);
  }
}
*/
 
void goto_angle_better(double angle) {
  double error = byte_to_angle(decodePosition(readEncoderPosition())) - angle;
  double abs_error = abs(byte_to_angle(decodePosition(readEncoderPosition())) - angle);
  int pulses_to_target = abs_error*0.95/0.22;
  if(error < 0)
      n_pulse(pulses_to_target, DIR_ANTICLOCKWISE);
    else
      n_pulse(pulses_to_target, DIR_CLOCKWISE);
 
  while(abs(byte_to_angle(decodePosition(readEncoderPosition())) - angle) > TOLERANCE) {
    double curr_position = byte_to_angle(decodePosition(readEncoderPosition()));
    if(byte_to_angle(curr_position) == NULL) {
      Serial.println("decode error");
      return;
    }
    double error = curr_position - angle;
 
    if(error < 0)
      n_pulse(pulses_to_target, DIR_ANTICLOCKWISE);
    else
      n_pulse(pulses_to_target, DIR_CLOCKWISE);
  }
}
 
 
void n_pulse(int n, bool direction) {
  for(int i=0; i<n; i++) {
    one_pulse(direction);
  }
}
 
void one_pulse(bool direction) {
  //set direction
  //unsigned long init_time = micros();
  // Serial.print(DELAY);
  digitalWrite(DIR_PIN, direction);
 
  digitalWrite(PULSE_PIN, HIGH);
  delayMicroseconds(DELAY); 
/* unsigned long curr_time = millis();
  while(millis()-curr_time < DELAY);  //delay
  */
 
  digitalWrite(PULSE_PIN, LOW);
  delayMicroseconds(DELAY); 
  /*curr_time = millis();
  while(millis()-curr_time < DELAY);  //delay
  
  unsigned long end_time = micros();
  Serial.print("exe time");
  Serial.println(end_time - init_time);
*/
}
 
double byte_to_angle(uint16_t b) {
  return (double) b/RESOLUTION_ENCODER*360.0 - 180.0;
}
 
//uint16_t deg_to_byte(double angle)
 
uint16_t  readEncoderPosition()  {
  link.println("P");
 
  uint32_t t0 = millis();
  while (!link.available()){
    if (millis() - t0 > 500) return NULL;
    continue;
  }
 
  String msg = link.readStringUntil('\n');
  msg = msg.substring(2);
  msg.trim();
  return msg.toInt();
 
  //set the CS signal to low  
//  digitalWrite(cs_pin, LOW);
//  delayMicroseconds(3); 
//  //read the two bytes for position from the encoder, starting with the high byte  
//  uint16_t encoderPosition = SPI.transfer(AMT22_NOP) << 8; //shift up 8 bits because this is the high byte 
//  delayMicroseconds(3);  
//  encoderPosition |= SPI.transfer(AMT22_NOP); //we do not need a specific command to get the encoder position, just no-op  
  //set the CS signal to high  
//  digitalWrite(cs_pin, HIGH);
//  return encoderPosition;
}
 
void setZeroSPI() {
  pinMode(cs_pin, OUTPUT);
  digitalWrite(cs_pin, HIGH);
 
  // On Uno, keep SS (D10) as OUTPUT even if CS is elsewhere
  pinMode(10, OUTPUT);
 
  SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE0)); // Mode 0
  delayMicroseconds(5);
 
  digitalWrite(cs_pin, LOW);
  delayMicroseconds(3);
 
  uint8_t r1 = SPI.transfer(AMT22_NOP);
  delayMicroseconds(3);
  uint8_t r2 = SPI.transfer(AMT22_ZERO);
 
  delayMicroseconds(3);
  digitalWrite(cs_pin, HIGH);
 
  SPI.endTransaction();
 
  // Encoder saves zero then resets; allow startup time and keep shaft still
  delay(300);
 
  //Serial.print("resp bytes: 0x"); Serial.print(r1, HEX);
  //Serial.print(" 0x"); Serial.println(r2, HEX);
}
/*
void setZeroSPI() {   
  //set CS to low
  Serial.println("here");
  digitalWrite(cs_pin, LOW);   
  delayMicroseconds(3);   
  //send the first byte of the command
  SPI.transfer(AMT22_NOP);
  delayMicroseconds(3);
  //send the second byte of the command
  SPI.transfer(AMT22_ZERO);
  delayMicroseconds(3);
  //set CS to high
  digitalWrite(cs_pin, HIGH);
  delay(250); //250 millisecond delay to allow the encoder to reset 
}  */
 
uint16_t decodePosition(uint16_t raw) {
  // Not using SPI to communicate with the arduino
  //if (!verifyChecksumSPI(raw)) return NULL;
 
  uint16_t pos = ((raw & 0x3FFF) + halfRange) & 0x3FFF;   // Center the angle around 180deg to avoid that oscillations around 0 goes between 0 and 360deg
  if (IS_12_BIT) pos >>= 2;
 
  return pos;
}
 
void removeCommunicationBits(uint16_t message) 
{
if (verifyChecksumSPI(message)) //position was good
  {    
    message &= 0x3FFF; //discard upper two checksum bits 
    // Center the angle around 180deg to avoid that oscillations around 0 goes between 0 and 360deg
    message = (message + halfRange) & 0x3FFF;  // <<< SHIFT BY HALF RANGE
 
    if (IS_12_BIT) 
    {
      message = message >> 2; //on a 12-bit encoder, the lower two bits will always be zero
      Serial.print(message, DEC); //print the position in decimal format
      Serial.write('\n');  
    }
    else
    {
      Serial.print(message, DEC); //print the position in decimal format
      Serial.write('\n'); 
    }
  } 
else //position is bad
  {  
      Serial.print("Encoder position error.\n");
  }
}  
 
bool verifyChecksumSPI(uint16_t message) 
{    
  //checksum is invert of XOR of bits, so start with 0b11, so things end up inverted   
  uint16_t checksum = 0x3;  
  for(int i = 0; i < 14; i += 2)    
  {    
    checksum ^= (message >> i) & 0x3;   
  }    
  return checksum == (message >> 14);  
}
