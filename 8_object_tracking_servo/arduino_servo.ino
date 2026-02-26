/*
  Arduino Sketch: Face-Tracking Servo Controller
  ================================================
  Receives a servo angle (0–180) over Serial from Python.
  Moves a servo motor to that angle.

  Wiring
  ------
  Servo Signal  → Pin 9
  Servo VCC     → 5V (or external 5V supply for high-torque servos)
  Servo GND     → GND

  Upload this sketch, then run face_servo_tracker.py on your PC.
*/

#include <Servo.h>

Servo myServo;             // Servo object
const int SERVO_PIN = 9;   // PWM pin (must support PWM)
int currentAngle = 90;     // Start at centre

void setup() {
  Serial.begin(9600);          // Must match BAUD_RATE in Python script
  myServo.attach(SERVO_PIN);
  myServo.write(currentAngle); // Centre servo on power-up
  Serial.println("Arduino ready.");
}

void loop() {
  // Read an angle from Serial if available
  if (Serial.available() > 0) {
    String data  = Serial.readStringUntil('\n');
    data.trim();
    int angle = data.toInt();

    // Constrain to safe range and move
    angle = constrain(angle, 0, 180);
    myServo.write(angle);
    currentAngle = angle;

    // Echo back for debugging (optional)
    Serial.print("Moved to: ");
    Serial.println(angle);
  }
}
