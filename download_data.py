import os
import urllib.request
import zipfile
import shutil

# 1. 다운로드 경로 및 폴더 설정
DATA_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
ZIP_PATH = "esc50.zip"
EXTRACT_PATH = "esc50_temp"
TARGET_DIR = "recordings"

print("📥 웹에서 표준 오디오 데이터셋 다운로드 중... (약 600MB, 시간이 걸릴 수 있습니다)")
urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
print("📦 다운로드 완료! 압축 해제 중...")

with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
    zip_ref.extractall(EXTRACT_PATH)

# 압축 해제된 실제 폴더명 찾기
extracted_folder = os.path.join(EXTRACT_PATH, os.listdir(EXTRACT_PATH)[0])
audio_src_dir = os.path.join(extracted_folder, "audio")
meta_file_path = os.path.join(extracted_folder, "meta", "esc50.csv")

# 2. 필요한 동물 매칭 타겟 설정 (ESC-50 데이터셋 내 카테고리 이름)
# 데이터셋 내에 존재하는 대표적인 동물 카테고리 4개입니다.
ANIMAL_TARGETS = {
    "dog": "dog",          # 늑대/개 대용
    "cat": "cat",          # 고양이
    "rooster": "rooster",  # 닭 (양 대신 사용 가능)
    "frog": "frog"         # 개구리 (사자 대신 개성있는 소리로 대체 가능)
}

# 대상 폴더 생성
for target_name in ANIMAL_TARGETS.values():
    os.makedirs(os.path.join(TARGET_DIR, target_name), exist_ok=True)

print("📂 필요한 동물 소리 파일 분류 및 정돈 중...")

# CSV 파일 분석하여 파일 복사
with open(meta_file_path, "r", encoding="utf-8") as f:
    lines = f.readlines()[1:]  # 헤더 제외
    for line in lines:
        parts = line.strip().split(",")
        filename = parts[0]
        category = parts[3]  # category column

        if category in ANIMAL_TARGETS:
            src_file = os.path.join(audio_src_dir, filename)
            dst_dir = os.path.join(TARGET_DIR, ANIMAL_TARGETS[category])
            dst_file = os.path.join(dst_dir, filename)
            shutil.copy(src_file, dst_file)

# 3. 임시 파일 삭제 및 정리
print("🧹 임시 파일 청소 중...")
os.remove(ZIP_PATH)
shutil.rmtree(EXTRACT_PATH)

print("\n✅ 모든 준비가 끝났습니다!")
print(f"'{TARGET_DIR}' 폴더 안에 동물별 소리 데이터가 완벽하게 정돈되었습니다.")
print(os.listdir(TARGET_DIR))