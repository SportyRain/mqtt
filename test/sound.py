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
LABELS = ['늑대', '고양이', '사자', '양']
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

buffer = []
is_recording = False

def compute_rms(samples):
    """ 입력 음성의 크기(에너지) 계산 """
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
    print(f"[결과] 닮은 동물: {LABELS[pred]}")

def audio_callback(indata, frames, time_info, status):
    global buffer, is_recording
    
    mono = np.mean(indata, axis=1)
    rms = compute_rms(mono)

    # 설정한 문턱값보다 큰 소리가 들어오면 인지 시작
    if rms > RMS_THRESHOLD and not is_recording:
        print("🎙️  목소리 감지중...")
        is_recording = True
        buffer.extend(mono)
    elif is_recording:
        buffer.extend(mono)
        # 0.5초 분량의 데이터가 모이면 분석
        if len(buffer) >= HALF_SECOND:
            chunk = np.array(buffer)
            buffer = []
            is_recording = False
            analyze_voice(chunk)

# --- 3. 실행부 ---
if __name__ == "__main__":
    print("=========================================")
    print(" AI 동물 목소리 분석기 가동 중... 소리를 내세요.")
    print("=========================================")
    
    # 우분투 22.04 환경 오디오 스트림 오픈
    try:
        with sd.InputStream(callback=audio_callback, channels=1, samplerate=SAMPLE_RATE, blocksize=1024):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n프로그램을 종료합니다.")