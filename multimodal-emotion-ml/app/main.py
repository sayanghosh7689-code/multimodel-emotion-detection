import io, joblib, warnings, numpy as np, json
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from app.features import EMO, load_image, image_features, load_wav, audio_features
from app.fusion import fuse
warnings.filterwarnings("ignore")
app = FastAPI(title="Multimodal Emotion-Label Classifier (research prototype)")
M = joblib.load("models/models.joblib"); W = M["weights"]

def summarize(p):
    p = np.asarray(p); i = int(p.argmax()); ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
    return dict(label=EMO[i] if list(M["text"].classes_) == EMO else str(M["text"].classes_[i]), confidence=round(float(p[i]), 3),
                uncertainty=round(ent, 3), probabilities={str(c): round(float(x), 3) for c, x in zip(M["text"].classes_, p)})

@app.get("/")
def home(): return FileResponse("static/index.html")

@app.post("/api/predict")
async def predict(image: UploadFile | None = File(None), audio: UploadFile | None = File(None), text: str | None = Form(None)):
    P = {}
    try:
        if image and image.filename: P["image"] = M["image"].predict_proba([image_features(load_image(io.BytesIO(await image.read())))])[0]
        if audio and audio.filename: P["audio"] = M["audio"].predict_proba([audio_features(load_wav(io.BytesIO(await audio.read())))])[0]
    except Exception as e: raise HTTPException(422, f"Could not read input (image: png/jpg, audio: .wav): {e}")
    if text and text.strip(): P["text"] = M["text"].predict_proba([text])[0]
    if not P: raise HTTPException(422, "Provide at least one of: image, audio, text")
    res = dict(modalities={m: summarize(p) for m, p in P.items()}, used=list(P))
    if len(P) > 1:
        res["combined"] = summarize(fuse(P, W)); labs = {v["label"] for v in res["modalities"].values()}
        res["modalities_disagree"] = len(labs) > 1
    res["caveats"] = ["Predicts dataset-style expression labels, not a person's true feelings.",
                      "Trained on synthetic stand-in data; separate (unaligned) modality models fused late.",
                      "Not for employment, education, healthcare or other consequential decisions."]
    if min(v["confidence"] for v in res["modalities"].values()) < .5: res["caveats"].append("Some outputs have low confidence.")
    return res

@app.get("/api/metrics")
def metrics(): return json.load(open("reports/metrics.json"))
