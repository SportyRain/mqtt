import RPi.GPIO as GPIO
import time

# 사용할 GPIO 핀 번호 (BCM 모드 기준)
LED1_PIN = 17   # GPIO17 (핀 11)
LED2_PIN = 27   # GPIO27 (핀 13)

# GPIO 설정
GPIO.setmode(GPIO.BCM)        # 핀 넘버링을 BCM으로
GPIO.setup(LED1_PIN, GPIO.OUT)
GPIO.setup(LED2_PIN, GPIO.OUT)

try:
    while True:
        # LED1 ON, LED2 OFF
        GPIO.output(LED1_PIN, GPIO.HIGH)
        GPIO.output(LED2_PIN, GPIO.LOW)
        time.sleep(0.05)  # 1초

        # LED1 OFF, LED2 ON
        GPIO.output(LED1_PIN, GPIO.LOW)
        GPIO.output(LED2_PIN, GPIO.HIGH)
        time.sleep(0.05)  # 1초

except KeyboardInterrupt:
    # Ctrl+C 입력 시 실행
    print("프로그램 종료")

finally:
    # GPIO 상태 초기화
    GPIO.cleanup()