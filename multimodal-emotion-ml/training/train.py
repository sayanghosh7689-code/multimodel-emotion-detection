import sys, json, joblib, warnings, numpy as np, pandas as pd
sys.path.insert(0, "."); warnings.filterwarnings("ignore")
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix
from app.features import EMO, image_features, audio_features
from app.fusion import fuse

d = np.load("data/synthetic.npz"); tx = pd.read_csv("data/text.csv")
FI = np.array([image_features(a) for a in d["Xi"]]); FA = np.array([audio_features(a) for a in d["Xa"]])
data = {"image": (FI, d["yi"], d["gi"]), "audio": (FA, d["ya"], d["ga"]), "text": (tx.text.values, tx.label.values, np.arange(len(tx)))}
def cands(m):
    mk = (lambda c: make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), c)) if m == "text" else (lambda c: make_pipeline(StandardScaler(), c))
    return {"LogReg": mk(LogisticRegression(max_iter=3000)), "SVM": mk(SVC(probability=True, random_state=0)),
            "KNN": mk(KNeighborsClassifier(7)), "RandomForest": mk(RandomForestClassifier(200, random_state=0))}
out, final, tests = {"single": {}}, {}, {}
for m, (X, y, g) in data.items():
    tr, te = next(GroupShuffleSplit(1, test_size=.25, random_state=0).split(X, y, g))   # subject-independent
    Xtr, ytr, gtr = X[tr], y[tr], g[tr]; cv = {}
    for n, p in cands(m).items(): cv[n] = float(cross_val_score(p, Xtr, ytr, groups=gtr, cv=GroupKFold(4), scoring="f1_macro").mean())
    b = max(cv, key=cv.get); mdl = cands(m)[b].fit(Xtr, ytr); pr = mdl.predict(X[te])
    out["single"][m] = dict(cv_macro_f1=cv, best=b, test_macro_f1=float(f1_score(y[te], pr, average="macro")),
        test_balanced_acc=float(balanced_accuracy_score(y[te], pr)), confusion=confusion_matrix(y[te], pr, labels=EMO).tolist())
    print(m, "best", b, round(out["single"][m]["test_macro_f1"], 3)); final[m] = mdl; tests[m] = te
w = {m: out["single"][m]["cv_macro_f1"][out["single"][m]["best"]] for m in data}
# SIMULATED fusion test: pair held-out samples of the same label across the 3 SEPARATE datasets
rng = np.random.default_rng(1); trip = []
for e in EMO:
    idx = {m: [i for i in tests[m] if data[m][1][i] == e] for m in data}
    for _ in range(150): trip.append((e, *(rng.choice(idx[m]) for m in ("image", "audio", "text"))))
def run(drop=(), noisy=None):
    yt, yp = [], []
    for e, i, a, t in trip:
        P = {}
        if "image" not in drop:
            im = d["Xi"][i] + (rng.normal(0, noisy, (32, 32)) if noisy else 0); P["image"] = final["image"].predict_proba([image_features(np.clip(im, 0, 1))])[0]
        if "audio" not in drop: P["audio"] = final["audio"].predict_proba([FA[a]])[0]
        if "text" not in drop: P["text"] = final["text"].predict_proba([tx.text.values[t]])[0]
        cl = final["image"].classes_; yp.append(cl[np.argmax(fuse(P, w))]); yt.append(e)
    return float(f1_score(yt, yp, average="macro"))
out["late_fusion_simulated"] = {"all_three": run(), "no_image": run(("image",)), "no_audio": run(("audio",)), "no_text": run(("text",)),
    "image_only": run(("audio", "text")), "audio_only": run(("image", "text")), "text_only": run(("image", "audio")), "noisy_image_sigma_0.5": run(noisy=.5)}
out["note"] = "Synthetic data; fusion test pairs same-label samples from SEPARATE datasets (not synchronized). Optimistic by construction - re-run on real data."
print(json.dumps(out["late_fusion_simulated"], indent=1))
json.dump(out, open("reports/metrics.json", "w"), indent=2)
final["weights"] = w; joblib.dump(final, "models/models.joblib")
