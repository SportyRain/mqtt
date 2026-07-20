import numpy as np
import sounddevice as sd
import time
import RPi.GPIO as GPIO
import onnxruntime as ort
from scipy.signal import butter, lfilter

# --- 1. 환경 설정 및 GPIO 세팅 ---
SAMPLE_RATE = 16000
RECORD_SECONDS = 1.2
TOTAL_SAMPLES = int(SAMPLE_RATE * RECORD_SECONDS)
FIXED_LENGTH = SAMPLE_RATE 

# 기본 감도 설정 (캘리브레이션으로 갱신됨)
RMS_THRESHOLD = 0.08  
SILENCE_CHUNKS_LIMIT = 5 # 소리가 끊긴 후 녹음을 종료할 여유 구간

LABELS = ['고양이', '개', '개구리']
MODEL_PATH = 'audiocnnmodel.onnx'

LED1_PIN = 17
LED2_PIN = 27

GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
GPIO.setup(LED1_PIN, GPIO.OUT)
GPIO.setup(LED2_PIN, GPIO.OUT)

# 초기화 시 LED 끄기
GPIO.output(LED1_PIN, GPIO.LOW)
GPIO.output(LED2_PIN, GPIO.LOW)

# --- 2. 디지털 필터 (잡음 제거) ---
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=150.0, highcut=4000.0, fs=16000, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y.astype(np.float32)

# --- 3. ONNX 세션 초기화 ---
try:
    session = ort.InferenceSession(MODEL_PATH)
    input_name = session.get_inputs()[0].name
except Exception as e:
    print(f"❌ 모델 로드 실패: {e}\n'convert.py'가 정상 실행되어 .onnx 파일이 생성되었는지 꼭 확인하세요.")
    exit()

buffer = np.array([], dtype=np.float32)
is_recording = False
silence_chunks = 0 # 무음 구간 카운트

def compute_rms(samples):
    if len(samples) == 0:
        return 0.0
    return np.sqrt(np.mean(np.square(samples)))

def control_led_by_animal(animal_name):
    print(f"💡 LED 연동중... ({animal_name} 모드)")
    # 안전하게 이전 상태 초기화
    GPIO.output(LED1_PIN, GPIO.LOW)
    GPIO.output(LED2_PIN, GPIO.LOW)
    
    if animal_name == '고양이':
        GPIO.output(LED1_PIN, GPIO.HIGH)
    elif animal_name == '개':
        GPIO.output(LED2_PIN, GPIO.HIGH)
    elif animal_name == '개구리':
        GPIO.output(LED1_PIN, GPIO.HIGH)
        GPIO.output(LED2_PIN, GPIO.HIGH)
        
    time.sleep(2.0)
    # 점등 유지 후 끄기
    GPIO.output(LED1_PIN, GPIO.LOW)
    GPIO.output(LED2_PIN, GPIO.LOW)

def analyze_voice(voice_data):
    # 1. 밴드패스 필터 적용 (기본 노이즈 제거)
    filtered_data = bandpass_filter(voice_data)

    # 2. 유효 데이터 확인
    max_val = np.max(np.abs(filtered_data))
    if max_val < 0.05:  # 감도 기준 완화
        print("⚠️ 소리가 너무 작아 무시합니다.")
        return

    # 3. 모델 규격에 맞게 1초 분량(FIXED_LENGTH)으로 맞춤
    if len(filtered_data) < FIXED_LENGTH:
        pad_len = FIXED_LENGTH - len(filtered_data)
        normalized_sound = np.pad(filtered_data, (0, pad_len), 'constant')
    else:
        normalized_sound = filtered_data[:FIXED_LENGTH]

    # 오디오 신호 정규화 (-1.0 ~ 1.0 범위)
    current_max = np.max(np.abs(normalized_sound))
    if current_max > 0:
        normalized_sound = normalized_sound / current_max

    # ==================== [특색 및 패턴 분석 엔진] ====================
    amplitude_envelope = np.abs(normalized_sound)
    
    # 임계값을 낮춰서 실질적인 소리 길이를 더 잘 포착하도록 조정
    threshold = 0.15 
    active_frames = np.sum(amplitude_envelope > threshold)
    duration_ratio = active_frames / FIXED_LENGTH 
    
    sound_diff = np.mean(np.abs(np.diff(amplitude_envelope)))
    
    print(f"\n[📊 울음소리 물리 패턴 분석]")
    print(f" - 소리 지속 비율: {duration_ratio * 100:.1f}%")
    print(f" - 소리 변화도(거칠기): {sound_diff:.4f}")
    # ==================================================================

    # 4. AI 모델 추론
    tensor = normalized_sound[np.newaxis, np.newaxis, :].astype(np.float32)
    try:
        outputs = session.run(None, {input_name: tensor})
    except Exception as e:
         print(f"❌ 추론 오류: {e}")
         return
         
    # 5. Softmax 확률 변환 방어코드 추가 (오버플로우 방지)
    logits = np.array(outputs[0][0], dtype=np.float64) # 정확도를 위해 float64 사용
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / np.sum(exp_logits)
    
    pred = int(np.argmax(probabilities))
    confidence = float(probabilities[pred])
    detected_animal = LABELS[pred]

    # ==================== [패턴 기반 오판 필터링 가이드] ====================
    # 임계값 미세 조정
    if detected_animal == '고양이' and duration_ratio < 0.25:
        print("💡 [패턴 경고] 소리 길이가 너무 짧아 '개'로 재검토")
        pred = 1 
        confidence = probabilities[1]
        detected_animal = '개'

    elif detected_animal == '개' and duration_ratio > 0.50:
        print("💡 [패턴 경고] 소리가 너무 길어 '고양이'로 재검토")
        pred = 0
        confidence = probabilities[0]
        detected_animal = '고양이'
        
    elif sound_diff > 0.015 and detected_animal != '개구리':
        if probabilities[2] > 0.15: 
            print("💡 [패턴 경고] 거친 소리 패턴 감지 - '개구리'로 보정")
            pred = 2
            confidence = probabilities[2]
            detected_animal = '개구리'
    # ==================================================================

    print(f"\n[AI 분석 결과]")
    print(f" - 고양이: {probabilities[0]*100:.1f}%")
    print(f" - 개: {probabilities[1]*100:.1f}%")
    print(f" - 개구리: {probabilities[2]*100:.1f}%")

    # 최종 확정 신뢰도 기준
    if confidence < 0.55:
        print(f"⚠️ 종합 신뢰도({confidence*100:.1f}%)가 기준(55%) 미달입니다.")
        print("\n🎙️ 다시 대기 중...")
        return

    print(f"\n📢 [확정] 닮은 동물: {detected_animal} (확신도: {confidence*100:.1f}%)")
    control_led_by_animal(detected_animal)
    print("\n🎙️ 다시 대기 중... 소리를 내보세요.")

def audio_callback(indata, frames, time_info, status):
    global buffer, is_recording, silence_chunks
    
    if status:
        print(f"⚠️ 오디오 버퍼 오버런/언더런 상태: {status}")

    mono = np.mean(indata, axis=1)
    filtered_mono = bandpass_filter(mono)
    rms = compute_rms(filtered_mono)

    # 1. 소리가 트리거 임계값을 넘었을 때 녹음 시작
    if rms > RMS_THRESHOLD:
        if not is_recording:
            print(f"\n🎙️ 감지됨 (RMS: {rms:.4f})! 녹음 중...")
            is_recording = True
            buffer = mono 
            silence_chunks = 0
        else:
            buffer = np.concatenate([buffer, mono])
            silence_chunks = 0 # 소리가 나면 무음 카운트 초기화
            
    # 2. 녹음 중인데 소리가 기준치 이하로 떨어졌을 때
    elif is_recording:
        buffer = np.concatenate([buffer, mono])
        silence_chunks += 1
        
        # 목표 길이에 도달했거나, 무음이 일정 기간 지속되면 녹음 종료
        if len(buffer) >= TOTAL_SAMPLES or silence_chunks > SILENCE_CHUNKS_LIMIT:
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

# --- 4. 자동 주변 소음 측정 장치 (Calibration) ---
def calibrate_microphone(device_id):
    global RMS_THRESHOLD
    print("🔇 1.5초간 배경 소음을 측정합니다...")
    
    try:
        noise_capture = sd.rec(int(SAMPLE_RATE * 1.5), samplerate=SAMPLE_RATE, channels=1, device=device_id, dtype='float32')
        sd.wait()
        
        filtered_noise = bandpass_filter(noise_capture.flatten())
        avg_noise_rms = compute_rms(filtered_noise)
        
        # 최소 문턱값을 더 낮추어 민감도를 올림 (0.06 -> 0.03)
        RMS_THRESHOLD = max(0.03, avg_noise_rms * 3.0) 
        print(f"✅ 환경 캘리브레이션 완료. 기준 임계값: {RMS_THRESHOLD:.4f}")
    except Exception as e:
        print(f"⚠️ 캘리브레이션 실패: {e}. 기본값을 유지합니다.")

# --- 5. 메인 루프 ---
if __name__ == "__main__":
    print("=========================================")
    print(" AI 동물 목소리 분석기 (버전 업그레이드)")
    print("=========================================")
    
    target_device = find_logitech_device()
    if target_device is not None:
        print(f"✅ 인식된 오디오 장치: [ID: {target_device}] {sd.query_devices(target_device)['name']}")
    else:
        print("⚠️ 로지텍/USB 장치를 찾지 못했습니다. 시스템 기본 장치를 사용합니다.")
    
    calibrate_microphone(target_device)
    
    print("\n🎙️ 마이크 대기 중... 개, 고양이, 개구리 소리를 내보세요!\n")

    try:
        # blocksize=2048로 설정하여 콜백이 너무 자주 호출되는 것을 방지 (안정성 증가)
        with sd.InputStream(callback=audio_callback, 
                            channels=1, 
                            samplerate=SAMPLE_RATE, 
                            blocksize=2048, 
                            device=target_device):
            while True:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\n프로그램을 종료합니다.")
        
    finally:
        GPIO.cleanup()
        print("GPIO 핀 리셋 완료.")