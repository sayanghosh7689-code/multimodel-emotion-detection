"""SYNTHETIC stand-ins for three SEPARATE datasets (like FER-2013 / RAVDESS / GoEmotions). Not aligned samples."""
import numpy as np, random, pandas as pd, sys
sys.path.insert(0, "."); from app.features import EMO, SR
rng = np.random.default_rng(0); random.seed(0)

def face(e, s, r):
    im = np.full((32, 32), .3, np.float32); dx, dy = s["dx"], s["dy"]
    def p(x, y, v=1.): 
        x, y = int(round(x + dx)), int(round(y + dy))
        if 0 <= x < 32 and 0 <= y < 32: im[y, x] = v
    for ex in (10, 21):
        for a in (0, 1):
            for b in (0, 1): p(ex + a, 12 + b)
    slope = {"angry": .45, "sad": -.45, "happy": 0, "neutral": 0}[e] + r.normal(0, .08); base = 8 if e != "happy" else 7
    for x in range(6, 14): p(x, base + (x - 6) * slope * 1)           # left brow (inner end = x=13)
    for x in range(18, 26): p(x, base + (25 - x) * slope * 1)          # right brow
    curv = {"happy": -3, "sad": 3, "angry": 1.2, "neutral": 0}[e] + r.normal(0, .6)
    for x in range(9, 23): p(x, 25 - curv * ((x - 15.5) / 6.5) ** 2 + (curv < 0) * 0)
    return np.clip(im + r.normal(0, .12, im.shape), 0, 1).astype(np.float32)

P = {"angry": (230, 30, .8, .5), "happy": (270, 40, .6, .3), "neutral": (190, 10, .35, .1), "sad": (150, 12, .25, .15)}  # pitch, vibrato, amp, noise
def voice(e, s, r):
    f0, vib, amp, nz = P[e]; t = np.arange(SR) / SR; f0 = f0 * s["pm"] * r.uniform(.7, 1.3)
    ph = 2 * np.pi * np.cumsum(f0 + vib * np.sin(2 * np.pi * r.uniform(3, 6) * t)) / SR
    y = sum(np.sin(k * ph) / k for k in (1, 2, 3)) * amp * (1 + .3 * np.sin(2 * np.pi * 2 * t)) + r.normal(0, nz * .3, SR)
    return y.astype(np.float32)

T = {"angry": ["i am so furious right now", "this is unacceptable and i hate it", "stop it, you make me angry", "what a terrible annoying mess"],
     "happy": ["i am so happy today", "this is wonderful, i love it", "great news, i am thrilled", "what a lovely joyful surprise"],
     "sad":   ["i feel so sad and lonely", "i miss her and i am heartbroken", "this is depressing, i want to cry", "everything feels hopeless today"],
     "neutral": ["the meeting is at three o'clock", "i need to buy some milk", "the report is on the table", "the bus arrives at the station"]}
FILL = ["well", "honestly", "today", "and then", "i guess", "the other day"]
def sentence(e):
    s = random.choice(T[e])
    if random.random() < .35: s += " " + random.choice(T["neutral"])      # ambiguity
    return (random.choice(FILL) + " " if random.random() < .4 else "") + s

def subjects(n): return [dict(dx=int(rng.integers(-1, 2)), dy=int(rng.integers(-1, 2)), pm=rng.uniform(.7, 1.4)) for _ in range(n)]
def build(n, fn, ns=24):
    S = subjects(ns); lab, grp, raw = [], [], []
    for i in range(n):
        g = i % ns; e = EMO[(i // ns) % 4]; lab.append(e); grp.append(g); raw.append(fn(e, S[g], rng))
    return np.array(raw), np.array(lab), np.array(grp)
Xi, yi, gi = build(480, face); Xa, ya, ga = build(480, voice)
np.savez_compressed("data/synthetic.npz", Xi=Xi, yi=yi, gi=gi, Xa=Xa, ya=ya, ga=ga)
tx = [(sentence(e), e) for e in EMO for _ in range(200)]
for i in range(len(tx)):
    if random.random() < .05: tx[i] = (tx[i][0], random.choice(EMO))   # annotator noise
pd.DataFrame(tx, columns=["text", "label"]).to_csv("data/text.csv", index=False); print("ok", Xi.shape, Xa.shape, len(tx))
