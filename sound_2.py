import torch
import torch.nn as nn
import numpy as np
import sounddevice as sd
import time
import RPi.GPIO as GPIO  # LED 제어용 라이브러리 추가

# --- 1. 환경 설정 및 GPIO 세팅 ---
SAMPLE_RATE = 16000
HALF_SECOND = int(SAMPLE_RATE * 0.5)  # 0.5초 동안의 목소리를 수집
FIXED_LENGTH = SAMPLE_RATE             # 모델 입력용 고정 길이 (1초)
RMS_THRESHOLD = 0.03                  # 목소리 감지 임계값

# 실제 학습 데이터와 일치시킨 라벨 목록
LABELS = ['고양이', '개', '개구리', '수탉']
MODEL_PATH = 'audiocnnmodel.pth'

# LED 핀 번호 설정 (BCM 모드)
LED1_PIN = 17
LED2_PIN = 27

# GPIO 초기 설정
GPIO.setmode(GPIO.BCM)
GPIO.setup(LED1_PIN, GPIO.OUT)
GPIO.setup(LED2_PIN, GPIO.OUT)

# 대기 상태 표시 (시작 시 모든 LED 꺼둠)
GPIO.output(LED1_PIN, GPIO.LOW)
GPIO.output(LED2_PIN, GPIO.LOW)

# --- 2. CNN 모델 정의 ---
class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool3 = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Linear(64, len(LABELS))

    def forward(self, x):
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        return self.fc(x)

# 모델 로드 (라즈베리파이 CPU 모드 최적화)
device = torch.device("cpu")
model = AudioCNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# numpy 배열 버퍼로 변경 (메모리 및 CPU 오버헤드 감소)
buffer = np.array([], dtype=np.float32)
is_recording = False

def compute_rms(samples):
    """ 입력 음성의 크기(에너지) 계산 """
    if len(samples) == 0:
        return 0
    return np.sqrt(np.mean(samples**2))

def control_led_by_animal(animal_name):
    """ 동물 이름에 맞춰 LED 불빛 다르게 켜기 (2초 동안 유지 후 꺼짐) """
    print(f"💡 LED 연동중... ({animal_name} 모드)")
    
    if animal_name == '고양이':
        # LED 1만 켜기
        GPIO.output(LED1_PIN, GPIO.HIGH)
        GPIO.output(LED2_PIN, GPIO.LOW)
        time.sleep(2.0)
        
    elif animal_name == '개':
        # LED 2만 켜기
        GPIO.output(LED1_PIN, GPIO.LOW)
        GPIO.output(LED2_PIN, GPIO.HIGH)
        time.sleep(2.0)
        
    elif animal_name == '개구리':
        # 둘 다 동시에 켜기
        GPIO.output(LED1_PIN, GPIO.HIGH)
        GPIO.output(LED2_PIN, GPIO.HIGH)
        time.sleep(2.0)
        
    elif animal_name == '수탉':
        # 0.05초 간격으로 2초 동안 교차 깜빡임 (사이렌 효과)
        start_time = time.time()
        while time.time() - start_time < 2.0:
            GPIO.output(LED1_PIN, GPIO.HIGH)
            GPIO.output(LED2_PIN, GPIO.LOW)
            time.sleep(0.05)
            GPIO.output(LED1_PIN, GPIO.LOW)
            GPIO.output(LED2_PIN, GPIO.HIGH)
            time.sleep(0.05)

    # 동작 완료 후 다시 대기상태로 LED 소등
    GPIO.output(LED1_PIN, GPIO.LOW)
    GPIO.output(LED2_PIN, GPIO.LOW)

def analyze_voice(voice_data):
    """ 목소리를 분석하여 닮은 동물을 출력하고 LED 신호 전송 """
    # 1초 길이 맞추기
    if len(voice_data) < FIXED_LENGTH:
        pad_len = FIXED_LENGTH - len(voice_data)
        voice_data = np.concatenate([voice_data, np.zeros(pad_len, dtype=np.float32)])
    else:
        voice_data = voice_data[:FIXED_LENGTH]

    # 모델 추론 진행
    tensor = torch.tensor(voice_data, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
        pred = torch.argmax(output, dim=1).item()

    detected_animal = LABELS[pred]
    print(f"\n[결과] 닮은 동물: {detected_animal}")
    
    # 결과를 LED 불빛으로 표현
    control_led_by_animal(detected_animal)
    
    print("\n🎙️ 다시 대기 중... 마이크에 소리를 내보세요.")

def audio_callback(indata, frames, time_info, status):
    global buffer, is_recording
    
    mono = np.mean(indata, axis=1)
    rms = compute_rms(mono)

    if rms > RMS_THRESHOLD and not is_recording:
        print("\n🎙️  목소리 감지됨! 녹음 및 분석 중...")
        is_recording = True
        buffer = mono
    elif is_recording:
        buffer = np.concatenate([buffer, mono])
        if len(buffer) >= HALF_SECOND:
            chunk = buffer.copy()
            buffer = np.array([], dtype=np.float32)
            is_recording = False
            analyze_voice(chunk)

def find_logitech_device():
    """ 연결된 USB 장치 리스트 중 로지텍 웹캠 인덱스 검색 """
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        name = dev['name'].lower()
        if 'logitech' in name or 'webcam' in name or 'usb' in name:
            if dev['max_input_channels'] > 0:
                return i
    return None

# --- 3. 실행부 ---
if __name__ == "__main__":
    print("=========================================")
    print(" AI 동물 목소리 분석기 (LED 연동 버전)")
    print("=========================================")
    
    target_device = find_logitech_device()
    if target_device is not None:
        print(f"✅ 사용 장치: [ID: {target_device}] {sd.query_devices(target_device)['name']}")
    else:
        print("⚠️ 로지텍 웹캠 장치를 찾지 못해 기본 입력 장치를 사용합니다.")
    
    print("🎙️ 마이크에 대고 아무 소리나 편하게 내보세요!\n")

    try:
        with sd.InputStream(callback=audio_callback, 
                            channels=1, 
                            samplerate=SAMPLE_RATE, 
                            blocksize=0, 
                            device=target_device):
            while True:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\n사용자에 의해 프로그램을 종료합니다.")
        
    finally:
        # 프로그램 종료 시 반드시 GPIO 핀 초기화하여 불이 켜진 채로 남지 않게 함
        GPIO.cleanup()
        print("GPIO 핀 리셋 완료. 종료되었습니다.")