import ssl
import paho.mqtt.client as mqtt
print(ssl.OPENSSL_VERSION)  # OpenSSL 3.0.16 11 Feb 2025

BROKER = "8048360dc7b44527a4448ed45cd2dc1f.s1.eu.hivemq.cloud"
PORT = 8883

USERNAME = "PIC00"
PASSWORD = "12345678"

PUB_TOPIC = "cmnd"
SUB_TOPIC = "cmnd"

def on_connect(client, userdata, flags, reason_code, properties=None):
    print("Connected")
    client.subscribe(SUB_TOPIC)

def on_message(client, userdata, msg):
    print(msg.topic, ":", msg.payload.decode())

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.username_pw_set(USERNAME, PASSWORD)
client.tls_set(cert_reqs=ssl.CERT_REQUIRED)

client.on_connect = on_connect
client.on_message = on_message

client.connect(BROKER, PORT)

# 백그라운드에서 수신 처리
client.loop_start()

while True:
    cmd = input("명령(ON/OFF/q): ")

    if cmd.lower() == "q":
        break

    client.publish(PUB_TOPIC, cmd)

client.loop_stop()
client.disconnect()