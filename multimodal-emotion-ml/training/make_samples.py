import sys, wave, numpy as np, random; sys.path.insert(0, ".")
from PIL import Image
exec(open("training/make_data.py").read().split("def subjects")[0])   # reuse generators
S = dict(dx=0, dy=0, pm=1.0)
for e in EMO:
    Image.fromarray((face(e, S, rng) * 255).astype(np.uint8)).resize((128, 128), Image.NEAREST).save(f"samples/{e}.png")
    y = voice(e, S, rng); w = wave.open(f"samples/{e}.wav", "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.clip(y / max(1, np.abs(y).max()), -1, 1) * 32000).astype(np.int16).tobytes()); w.close()
    open(f"samples/{e}.txt", "w").write(sentence(e))
