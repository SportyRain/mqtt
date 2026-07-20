import torch
import torch.nn as nn
import numpy as np
import sounddevice as sd
import time

# --- 1. 환경 설정 ---
SAMPLE_RATE = 16000
HALF_SECOND = int(SAMPLE_RATE * 0.5)  # 0.5초 동안의 목소리를 수집
FIXED_LENGTH = SAMPLE_RATE             # 모델 입력용 고정 길이 (1초)
RMS_THRESHOLD = 0.03                  # 목소리 감지 임계값 (주변 소음에 따라 0.01 ~ 0.05 사이 조정)

# 동물 목록 (터미널에 이 이름이 그대로 출력됩니다)
LABELS = ['고양이', '개', '개구리', '수탉']
MODEL_PATH = 'audiocnnmodel.pth'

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

def analyze_voice(voice_data):
    """ 목소리를 분석하여 닮은 동물을 터미널에 출력 """
    # 1초 길이 맞추기 (길이가 짧으면 뒤를 0으로 채움)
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

    # 터미널에 최종 결과만 깔끔하게 출력
    print(f"\n[결과] 닮은 동물: {LABELS[pred]}")
    print("🎙️ 다시 대기 중... 마이크에 소리를 내보세요.")

def audio_callback(indata, frames, time_info, status):
    global buffer, is_recording
    
    # 채널 평균화하여 Mono로 생성
    mono = np.mean(indata, axis=1)
    rms = compute_rms(mono)

    # 설정한 문턱값보다 큰 소리가 들어오면 녹음 시작
    if rms > RMS_THRESHOLD and not is_recording:
        print("\n🎙️  목소리 감지됨! 녹음 및 분석 중...")
        is_recording = True
        buffer = mono
    elif is_recording:
        # numpy concatenate를 통해 메모리 최적화 결합
        buffer = np.concatenate([buffer, mono])
        # 0.5초 분량의 데이터가 모이면 분석 실행
        if len(buffer) >= HALF_SECOND:
            chunk = buffer.copy()
            buffer = np.array([], dtype=np.float32)
            is_recording = False
            analyze_voice(chunk)

def find_logitech_device():
    """ 연결된 USB 장치 리스트 중 로지텍 웹캠(또는 마이크) 인덱스를 검색해 반환 """
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        name = dev['name'].lower()
        # 로지텍 웹캠은 보통 'logitech', 'webcam', 'usb audio' 중 하나의 이름을 가집니다.
        if 'logitech' in name or 'webcam' in name or 'usb' in name:
            if dev['max_input_channels'] > 0: # 입력이 가능한 마이크 장치인지 확인
                return i
    return None # 찾지 못하면 기본 장치로 수렴하게 함

# --- 3. 실행부 ---
if __name__ == "__main__":
    print("=========================================")
    print(" AI 동물 목소리 분석기 가동 중...")
    print("=========================================")
    
    # 자동으로 Logitech 마이크 탐색 및 할당
    target_device = find_logitech_device()
    if target_device is not None:
        print(f"✅ 사용 장치: [ID: {target_device}] {sd.query_devices(target_device)['name']}")
    else:
        print("⚠️ 로지텍 웹캠을 특정할 수 없어 우분투 기본 기본 마이크 장치를 사용합니다.")
    
    print("🎙️ 마이크에 대고 아무 소리나 편하게 내보세요!\n")

    # 우분투 22.04 환경 오디오 스트림 오픈
    try:
        with sd.InputStream(callback=audio_callback, 
                            channels=1, 
                            samplerate=SAMPLE_RATE, 
                            blocksize=0, # 최적의 시스템 버퍼 사이즈 가변 대응
                            device=target_device):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n프로그램을 안전하게 종료합니다.")