import numpy as np
import sounddevice as sd
import time
import RPi.GPIO as GPIO
import onnxruntime as ort

# --- 1. 환경 설정 및 GPIO 세팅 ---
SAMPLE_RATE = 16000
RECORD_SECONDS = 2.5
TOTAL_SAMPLES = int(SAMPLE_RATE * RECORD_SECONDS)
FIXED_LENGTH = SAMPLE_RATE

# [노이즈 필터 1] 마이크 감도 기준을 0.12로 더 올려, 미세 노이즈에는 녹음조차 시작 안 되게 차단
RMS_THRESHOLD = 0.15

LABELS = ['고양이', '개', '개구리']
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

def moving_average_filter(data, window_size=5):
    """ [노이즈 필터 2] 고주파 지지직 노이즈를 깎아주는 이동평균 필터(Low-pass effect) """
    window = np.ones(window_size) / window_size
    return np.convolve(data, window, mode='same')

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
    # 1. 감지된 소리의 최대 진폭(피크값)이 너무 작으면 노이즈로 간주하고 무시
    peak_val = np.max(np.abs(voice_data))
    if peak_val < 0.1:  
        print("⚠️ 감지된 소리가 너무 작아 분석을 취소합니다. (노이즈 필터링)")
        print("\n🎙️ 다시 대기 중... 마이크에 소리를 내보세요.")
        return

    # 2. [핵심 수정] 무조건 크기를 정확히 FIXED_LENGTH(16000)으로 맞춰줍니다.
    if len(voice_data) < FIXED_LENGTH:
        # 16000보다 작으면 뒤에 0을 채움 (Padding)
        pad_len = FIXED_LENGTH - len(voice_data)
        voice_data = np.concatenate([voice_data, np.zeros(pad_len, dtype=np.float32)])
    else:
        # 16000보다 크면 앞부분 16000개만 잘라냄 (Slicing)
        voice_data = voice_data[:FIXED_LENGTH]

    # 3. 오디오 데이터 정규화 (-1.0 ~ 1.0)
    max_val = np.max(np.abs(voice_data))
    if max_val > 0:
        voice_data = voice_data / max_val

    # 4. [타입 및 차원 교정] 1차원 배열(16000,) -> 3차원 배열(1, 1, 16000) 및 float32로 변환
    tensor = voice_data[np.newaxis, np.newaxis, :].astype(np.float32)

    # 5. ONNX Runtime으로 초고속 추론 수행
    outputs = session.run(None, {input_name: tensor})
    
    # 6. 모델의 생 예측 결과를 확률(Softmax) 값으로 변환
    logits = outputs[0][0]
    exp_logits = np.exp(logits - np.max(logits))  # 오버플로우 방지
    probabilities = exp_logits / np.sum(exp_logits)
    
    pred = np.argmax(probabilities)
    confidence = probabilities[pred]  # 확신도 계산 (0.0 ~ 1.0)
    
    # 각 동물별 확률 디버깅용 출력
    print(f"\n[AI 분석 결과]")
    for idx, label in enumerate(LABELS):
        print(f" - {label}: {probabilities[idx]*100:.1f}%")

    # 확신도가 70% (0.7) 미만이면 애매한 소리로 간주하고 필터링
    if confidence < 0.70:
        print(f"⚠️ 예측 결과({LABELS[pred]})의 확신률이 {confidence*100:.1f}%로 너무 낮아 무시합니다. (소음 필터링)")
        print("\n🎙️ 다시 대기 중... 마이크에 소리를 내보세요.")
        return

    detected_animal = LABELS[pred]
    print(f"\n📢 [확정] 닮은 동물: {detected_animal} (확신도: {confidence*100:.1f}%)")
    
    # LED 연동 동작 수행 (동작 중에는 마이크 콜백이 자연스레 잠시 멈춤)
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
    print(" AI 동물 목소리 분석기 (강력 노이즈 소멸 버전)")
    print("=========================================")
    
    target_device = find_logitech_device()
    if target_device is not None:
        print(f"✅ 사용 장치: [ID: {target_device}] {sd.query_devices(target_device)['name']}")
    else:
        print("⚠️ 로지텍 웹캠 장치를 찾지 못해 기본 입력 장치를 사용합니다.")
    
    print(f"🎙️ 마이크 세팅 완료 (감도: {RMS_THRESHOLD})")
    print("🎙️ 마이크에 가까이 대고 소리를 내보세요!\n")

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