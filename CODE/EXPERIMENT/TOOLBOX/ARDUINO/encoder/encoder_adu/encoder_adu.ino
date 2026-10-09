// THIS FILE IS FOR THE ENCODER (excuse the mess; to be refactored)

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

double TOLERANCE = 0.45;
#define RESOLUTION_ENCODER 16383

#define RESOLUTION_MOTOR 1600

// ARDUINO PINS
#define DIR_PIN 8
#define PULSE_PIN 9


#define DIR_CLOCKWISE HIGH
#define DIR_ANTICLOCKWISE LOW

// Set up connection between arduinos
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


void loop() {
  if (Serial.available()) {

    String cmd = Serial.readStringUntil('\n');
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
    else {
      link.println(cmd);
    }
  }

  // Arduino #2 messages
  if (link.available()) {
    String message = link.readStringUntil('\n');
    message.trim();

    if (message.length() == 0) return;

    if (message == "P") {
      uint16_t pos = readEncoderPosition();
      if (pos != NULL) {
        char* str;
        link.print("P ");
        link.println(pos);
      }
      else {
        link.println("ERR");
      }
    }
    else if (message == "H") {
      digitalWrite(cs_pin, HIGH); 
    }
    else if (message == "S") {
      //digitalWrite(cs_pin, LOW); 
      setZeroSPI();
      uint16_t pos = decodePosition(readEncoderPosition());
      if (pos != NULL) {
        char* str;
        link.print("P ");
        link.println(pos);
      }
    }
    else {
      Serial.println(message);
    }
  }
  
//  else if(cmd == "clock") {
//    one_pulse(DIR_CLOCKWISE);
//  }
//  else if(cmd == "anti") {
//    one_pulse(DIR_ANTICLOCKWISE);
//  }
//  else {
//    //sintax deg:45
//    String command = cmd.substring(0, 3);
//    if(command == "deg") {
//      String str_angle = cmd.substring(4);
//      double angle = str_angle.toDouble();
//      goto_angle(angle);
//      Serial.println("OK");
//    }
//    else if(command == "dbt") {
//      String str_angle = cmd.substring(4);
//      double angle = str_angle.toDouble();
//      goto_angle_better(angle);
//      Serial.println("OK");
//    }
//    else if(command == "deo") {
//      String str_angle = cmd.substring(4);
//      double angle = str_angle.toDouble();
//      goto_angle_OL(angle);
//      Serial.println("OK");
//    }
//    else if(command == "npc") {
//      String str_n = cmd.substring(4);
//      int n = str_n.toInt();
//      n_pulse(n, DIR_CLOCKWISE);
//      Serial.println("OK");
//    }
//    else if(command == "npa") {
//      String str_n = cmd.substring(4);
//      int n = str_n.toInt();
//      n_pulse(n, DIR_ANTICLOCKWISE);
//      Serial.println("OK");
//    }
//    else if(command == "del") {
//      /*String str_n = cmd.substring(4);
//      int n = str_n.toInt();*/
//      DELAY = cmd.substring(4).toInt();
//      Serial.println(DELAY);
//      Serial.println("OK");
//    }
//    else if(command == "tol") {
//      /*String str_n = cmd.substring(4);
//      int n = str_n.toInt();*/
//      TOLERANCE = cmd.substring(4).toDouble();
//      Serial.println(TOLERANCE);
//      Serial.println("OK");
//    }
//    else if(command == "rez") {
//      setZeroSPI();
//      Serial.println("OK");
//    }
//    else
//      Serial.println("UNKNOWN");
//  }
}

double byte_to_angle(uint16_t b) {
  return (double) b/RESOLUTION_ENCODER*360-180;
}

//uint16_t deg_to_byte(double angle)

uint16_t  readEncoderPosition()  {    
  //set the CS signal to low  
  digitalWrite(cs_pin, LOW); 
  delayMicroseconds(3); 
  //read the two bytes for position from the encoder, starting with the high byte  
  uint16_t encoderPosition = SPI.transfer(AMT22_NOP) << 8; //shift up 8 bits because this is the high byte 
  delayMicroseconds(3);
  encoderPosition |= SPI.transfer(AMT22_NOP); //we do not need a specific command to get the encoder position, just no-op  
  //set the CS signal to high  
  digitalWrite(cs_pin, HIGH);
  return encoderPosition;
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

uint16_t decodePosition(uint16_t raw) {
  if (!verifyChecksumSPI(raw)) return NULL;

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
