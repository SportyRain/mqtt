import ssl
import time
import RPi.GPIO as GPIO
import paho.mqtt.client as mqtt

# --- GPIO 설정 ---
LED1_PIN = 17   # GPIO17 (보드 핀 11)
LED2_PIN = 27   # GPIO27 (보드 핀 13)

GPIO.setmode(GPIO.BCM)
GPIO.setup(LED1_PIN, GPIO.OUT)
GPIO.setup(LED2_PIN, GPIO.OUT)

# 초기 상태: 둘 다 꺼짐
GPIO.output(LED1_PIN, GPIO.LOW)
GPIO.output(LED2_PIN, GPIO.LOW)

# --- MQTT 설정 ---
BROKER = "8048360dc7b44527a4448ed45cd2dc1f.s1.eu.hivemq.cloud"
PORT = 8883

USERNAME = "PIC00"
PASSWORD = "12345678"

PUB_TOPIC = "cmnd"
SUB_TOPIC = "cmnd"

def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"HiveMQ 연결 성공! (코드: {reason_code})")
    client.subscribe(SUB_TOPIC)

# 핸드폰(MQTT 앱)에서 메시지가 올 때 실행되는 콜백
def on_message(client, userdata, msg):
    try:
        # 수신된 메시지를 대문자로 변환하여 공백 제거
        payload = msg.payload.decode('utf-8').strip().upper()
        print(f"[수신] {msg.topic} : {payload}")

        if payload == "ON":
            # ON 명령 수신 시: LED1 켜기 / LED2 꺼기
            GPIO.output(LED1_PIN, GPIO.HIGH)
            GPIO.output(LED2_PIN, GPIO.LOW)
            print(">> LED1 ON / LED2 OFF")

        elif payload == "OFF":
            # OFF 명령 수신 시: 둘 다 끄기
            GPIO.output(LED1_PIN, GPIO.LOW)
            GPIO.output(LED2_PIN, GPIO.LOW)
            print(">> LED ALL OFF")

        elif payload == "TOGGLE":
            # 교대 교차 점등 (1초간 교대로 켜졌다 꺼짐)
            GPIO.output(LED1_PIN, GPIO.HIGH)
            GPIO.output(LED2_PIN, GPIO.LOW)
            time.sleep(1)
            GPIO.output(LED1_PIN, GPIO.LOW)
            GPIO.output(LED2_PIN, GPIO.HIGH)
            time.sleep(1)
            GPIO.output(LED1_PIN, GPIO.LOW)
            GPIO.output(LED2_PIN, GPIO.LOW)
            print(">> TOGGLE 작동 완료")

    except Exception as e:
        print(f"메시지 처리 실패: {e}")

# MQTT 클라이언트 초기화
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.username_pw_set(USERNAME, PASSWORD)
client.tls_set(cert_reqs=ssl.CERT_REQUIRED)

client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT)
client.loop_start()

try:
    print("MQTT 제어 시작. 핸드폰으로 'ON' 또는 'OFF' 메시지를 전송하세요.")
    print("종료하려면 'q' 입력 후 엔터를 누르세요.")
    
    while True:
        cmd = input("터미널 입력 명령(ON/OFF/q): ").strip().upper()

        if cmd == "Q":
            break

        # 라즈베리파이 터미널에서도 직접 발행 가능
        client.publish(PUB_TOPIC, cmd)

finally:
    # 프로그램 종료 시 깔끔하게 cleanup 수행
    print("종료 처리 중...")
    client.loop_stop()
    client.disconnect()
    GPIO.cleanup()  # GPIO 핀 초기화
    print("정상 종료되었습니다.")