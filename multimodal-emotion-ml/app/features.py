import wave, io, numpy as np
from PIL import Image
EMO = ["angry", "happy", "neutral", "sad"]; SR = 16000

def load_image(f):
    return np.asarray(Image.open(f).convert("L").resize((32, 32)), dtype=np.float32) / 255.0
def image_features(a):
    gy, gx = np.gradient(a)
    return np.concatenate([a.reshape(16, 2, 16, 2).mean((1, 3)).ravel(), [np.abs(gx).mean(), np.abs(gy).mean()]])

def load_wav(f):
    w = wave.open(f); n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    y = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
    if ch > 1: y = y.reshape(-1, ch).mean(1)
    if sr != SR: y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * SR / sr)), np.arange(len(y)), y)
    return y[:SR * 3]
def audio_features(y):
    y = y / (np.abs(y).max() + 1e-8) * np.abs(y).max()
    fr = np.stack([y[i:i + 1024] for i in range(0, max(len(y) - 1024, 1), 512)] or [np.zeros(1024)])
    rms = np.sqrt((fr ** 2).mean(1)); zcr = (np.diff(np.sign(fr), axis=1) != 0).mean(1)
    sp = np.abs(np.fft.rfft(fr * np.hanning(fr.shape[1]), axis=1)); fq = np.fft.rfftfreq(fr.shape[1], 1 / SR)
    cen = (sp * fq).sum(1) / (sp.sum(1) + 1e-8); roll = fq[(np.cumsum(sp, 1) >= .85 * sp.sum(1, keepdims=True)).argmax(1)]
    pit = []
    for f in fr[rms > .3 * rms.max()]:
        ac = np.correlate(f, f, "full")[len(f) - 1:]; lo, hi = SR // 500, SR // 70
        pit.append(SR / (lo + ac[lo:hi].argmax()))
    pit = np.array(pit or [0.0])
    return np.array([rms.mean(), rms.std(), zcr.mean(), cen.mean(), cen.std(), roll.mean(), pit.mean(), pit.std()])
