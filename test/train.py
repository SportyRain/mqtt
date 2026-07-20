import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scipy.io.wavfile as wav
from torch.utils.data import Dataset, DataLoader

# --- 1. 설정 및 라벨 매칭 ---
SAMPLE_RATE = 16000
FIXED_LENGTH = SAMPLE_RATE  # 1초 크기로 맞춤
# 실제 폴더 이름과 매칭되는 라벨 리스트 (인덱스 순서)
LABELS = ['cat', 'dog', 'frog']
DATA_DIR = './recordings'
MODEL_PATH = 'audiocnnmodel.pth'

# --- 2. 커스텀 데이터셋 정의 ---
class AnimalAudioDataset(Dataset):
    def __init__(self, data_dir, labels):
        self.file_paths = []
        self.labels = []
        
        for label_idx, label_name in enumerate(labels):
            folder_path = os.path.join(data_dir, label_name)
            if not os.path.exists(folder_path):
                continue
            for fname in os.listdir(folder_path):
                if fname.endswith('.wav'):
                    self.file_paths.append(os.path.join(folder_path, fname))
                    self.labels.append(label_idx)
                    
        print(f"Total audio files found: {len(self.file_paths)}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # 오디오 파일 읽기
        sr, data = wav.read(self.file_paths[idx])
        
        # 스테레오일 경우 모노로 변환
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
            
        data = data.astype(np.float32)
        
        # 정규화 (-1.0 ~ 1.0 범위로 맞추기)
        if np.max(np.abs(data)) > 0:
            data = data / np.max(np.abs(data))
            
        # 1초(16000 샘플) 길이 맞추기
        if len(data) < FIXED_LENGTH:
            pad_len = FIXED_LENGTH - len(data)
            data = np.concatenate([data, np.zeros(pad_len, dtype=np.float32)])
        else:
            data = data[:FIXED_LENGTH]
            
        return torch.tensor(data).unsqueeze(0), torch.tensor(self.labels[idx], dtype=torch.long)

# --- 3. CNN 모델 구조 (sound_1.py와 완전히 동일해야 함) ---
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

# --- 4. 학습 실행부 ---
if __name__ == "__main__":
    dataset = AnimalAudioDataset(DATA_DIR, LABELS)
    if len(dataset) == 0:
        print("❌ Error: recordings 폴더 안에 .wav 파일이 하나도 없습니다!")
        exit()
        
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    device = torch.device("cpu")
    model = AudioCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("🚀 학습을 시작합니다...")
    model.train()
    for epoch in range(15):  # 데이터셋 크기에 따라 에포크 수 조정 가능
        epoch_loss = 0
        for inputs, targets in loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1}/15 - Loss: {epoch_loss/len(loader):.4f}")
        
    # 모델 저장
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"🎉 학습 완료! 모델이 '{MODEL_PATH}'에 저장되었습니다.")