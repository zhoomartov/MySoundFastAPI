from fastapi import FastAPI, HTTPException, UploadFile, File
import uvicorn
import torch
import torch.nn as nn
from torchaudio import transforms
import torch.nn.functional as F
import io
import soundfile as sf
import torchaudio

torch_audio = FastAPI()

sr = 22050
n_mels = 64
max_len = 500

mel_transform = nn.Sequential(
    torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=n_mels),
    torchaudio.transforms.AmplitudeToDB()
)

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.AdaptiveAvgPool2d((8,8))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*8*8, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

labels = ['bolboit',
 'emne',
 'jakshy',
 'jok',
 'kana',
 'makul',
 'oi',
 'ooba',
 'raxmat',
 'salam']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleCNN().to(device)
model.load_state_dict(torch.load('model_my_dataset.pth', map_location=device))
model.eval()

def preprocess(waveform, sample_rate):
    if waveform.ndim > 1:
        waveform = waveform.mean(dim=1, keepdim=True)
    elif waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    if sample_rate != sr:
        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=sr)(waveform)

    spec = mel_transform(waveform)

    if spec.shape[-1] > max_len:
        spec = spec[:, :, :max_len]
    else:
        spec = F.pad(spec, (0, max_len - spec.shape[-1]))

    spec = (spec - spec.mean()) / (spec.std() + 1e-6)
    return spec

@torch_audio.post('/predict/')
async def predict(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='Empty file')

        waveform, sample_rate = sf.read(io.BytesIO(data), dtype='float32')
        waveform = torch.tensor(waveform, dtype=torch.float32)
        if waveform.ndim > 1:
            waveform = waveform.mean(dim=1)

        spec = preprocess(waveform, sample_rate).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(spec)
            pred_ind = torch.argmax(y_pred, dim=1).item()
            predicted_class = labels[pred_ind]

        return {"index": int(pred_ind), "sound": predicted_class}


    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {e}")

if __name__ == '__main__':
    uvicorn.run(torch_audio, host='127.0.0.1', port=8000)