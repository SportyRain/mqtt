import numpy as np
import sounddevice as sd
import time
import RPi.GPIO as GPIO
import onnxruntime as ort

# --- 1. 환경 설정 및 GPIO 세팅 ---
SAMPLE_RATE = 16000

# [조정 1] 수집하는 소리 길이를 기존 0.5초에서 1.2초로 늘려 판별 정보 극대화
RECORD_SECONDS = 2
TOTAL_SAMPLES = int(SAMPLE_RATE * RECORD_SECONDS)
FIXED_LENGTH = SAMPLE_RATE  # 모델 입력 규격 (1초)

# [조정 2] 마이크 감지 문턱값을 0.03에서 0.08로 대폭 올려 기본 지지직거리는 노이즈 무시
RMS_THRESHOLD = 0.1

LABELS = ['고양이', '개', '개구리', '수탉']
MODEL_PATH = 'audiocnnmodel.onnx'

LED1_PIN = 17
LED2_PIN = 27

GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
GPIO.setup(LED1_PIN, GPIO.OUT)
GPIO.setup(LED2_PIN, GPIO.OUT)

GPIO.output(LED1_PIN, GPIO.LOW)
GPIO.output(LED2_PIN, GPIO.LOW)

# --- 2. ONNX 세션 초기화 ---
try:
    session = ort.InferenceSession(MODEL_PATH)
    input_name = session.get_inputs()[0].name
except Exception as e:
    print(f"❌ 모델 로드 실패: {e}")
    exit()

buffer = np.array([], dtype=np.float32)
is_recording = False

def compute_rms(samples):
    if len(samples) == 0:
        return 0
    return np.sqrt(np.mean(samples**2))

def control_led_by_animal(animal_name):
    print(f"💡 LED 연동중... ({animal_name} 모드)")
    
    if animal_name == '고양이':
        GPIO.output(LED1_PIN, GPIO.HIGH)
        GPIO.output(LED2_PIN, GPIO.LOW)
        time.sleep(2.0)
    elif animal_name == '개':
        GPIO.output(LED1_PIN, GPIO.LOW)
        GPIO.output(LED2_PIN, GPIO.HIGH)
        time.sleep(2.0)
    elif animal_name == '개구리':
        GPIO.output(LED1_PIN, GPIO.HIGH)
        GPIO.output(LED2_PIN, GPIO.HIGH)
        time.sleep(2.0)
    elif animal_name == '수탉':
        start_time = time.time()
        while time.time() - start_time < 2.0:
            GPIO.output(LED1_PIN, GPIO.HIGH)
            GPIO.output(LED2_PIN, GPIO.LOW)
            time.sleep(0.05)
            GPIO.output(LED1_PIN, GPIO.LOW)
            GPIO.output(LED2_PIN, GPIO.HIGH)
            time.sleep(0.05)

    GPIO.output(LED1_PIN, GPIO.LOW)
    GPIO.output(LED2_PIN, GPIO.LOW)

def analyze_voice(voice_data):
    # 감지된 소리의 최대 진폭(피크값)이 너무 작으면 노이즈로 간주하고 무시
    peak_val = np.max(np.abs(voice_data))
    if peak_val < 0.1:  
        print("⚠️ 감지된 소리가 너무 작아 분석을 취소합니다. (노이즈 필터링)")
        print("\n🎙️ 다시 대기 중... 마이크에 소리를 내보세요.")
        return

    # 1초 길이 맞추기
    if len(voice_data) < FIXED_LENGTH:
        pad_len = FIXED_LENGTH - len(voice_data)
        voice_data = np.concatenate([voice_data, np.zeros(pad_len, dtype=np.float32)])
    else:
        voice_data = voice_data[:FIXED_LENGTH]

    # 오디오 데이터 정규화
    if np.max(np.abs(voice_data)) > 0:
        voice_data = voice_data / np.max(np.abs(voice_data))

    # ONNX 형식으로 가공 및 추론
    tensor = voice_data[np.newaxis, np.newaxis, :]
    outputs = session.run(None, {input_name: tensor})
    
    # [수정 부분] 모델의 생 예측 결과를 확률(Softmax) 값으로 변환
    logits = outputs[0][0]
    exp_logits = np.exp(logits - np.max(logits))  # 오버플로우 방지용 안전 장치
    probabilities = exp_logits / np.sum(exp_logits)
    
    pred = np.argmax(probabilities)
    confidence = probabilities[pred]  # 모델이 이 결과에 대해 확신하는 비율 (0.0 ~ 1.0)
    
    # 각 동물별 확률 디버깅용 출력
    print(f"\n[AI 분석 결과]")
    for idx, label in enumerate(LABELS):
        print(f" - {label}: {probabilities[idx]*100:.1f}%")

    # 확신율이 70% (0.7) 미만이면 결과를 내지 않고 무시합니다.
    if confidence < 0.70:
        print(f"⚠️ 예측 결과({LABELS[pred]})의 확신률이 {confidence*100:.1f}%로 너무 낮아 무시합니다. (소음 필터링)")
        print("\n🎙️ 다시 대기 중... 마이크에 소리를 내보세요.")
        return

    detected_animal = LABELS[pred]
    print(f"\n📢 [확정] 닮은 동물: {detected_animal} (확신도: {confidence*100:.1f}%)")
    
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
        # 지정된 길이만큼 소리가 찰 때까지 계속 수집
        if len(buffer) >= TOTAL_SAMPLES:
            chunk = buffer.copy()
            buffer = np.array([], dtype=np.float32)
            is_recording = False
            analyze_voice(chunk)

def find_logitech_device():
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
    print(" AI 동물 목소리 분석기 (필터링 강화 버전)")
    print("=========================================")
    
    target_device = find_logitech_device()
    if target_device is not None:
        print(f"✅ 사용 장치: [ID: {target_device}] {sd.query_devices(target_device)['name']}")
    else:
        print("⚠️ 로지텍 웹캠 장치를 찾지 못해 기본 입력 장치를 사용합니다.")
    
    print(f"🎙️ 마이크 세팅 완료 (감도: {RMS_THRESHOLD})")
    print("🎙️ 마이크에 가까이 대고 큰 소리로 동물 흉내를 내보세요!\n")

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
        GPIO.cleanup()
        print("GPIO 핀 리셋 완료. 종료되었습니다.")