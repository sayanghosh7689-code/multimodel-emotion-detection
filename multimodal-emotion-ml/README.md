# Multimodal Emotion-Label Classifier (Project 2 prototype)
Research prototype. Predicts expression labels (angry/happy/neutral/sad), not true emotions. Not for consequential decisions.

## Run
    pip install -r requirements.txt
    export PYTHONPATH=.                    # Windows: set PYTHONPATH=.
    python training/make_data.py           # SYNTHETIC stand-in data (image, audio, text - separate datasets)
    python training/train.py               # per-modality model comparison + late-fusion experiments -> reports/metrics.json
    python training/make_samples.py        # demo files in samples/
    uvicorn app.main:app --reload          # http://127.0.0.1:8000

## Moving to real data
Replace make_data.py with loaders for FER-2013 (images), RAVDESS/CREMA-D (audio) and GoEmotions (text), map labels to a common set,
keep subject-independent splits, and swap hand-made features for a CNN / Wav2Vec2 / BERT. Prefer a dataset with aligned
image+audio+text per sample; then add early fusion and a meta-classifier.
