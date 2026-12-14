import numpy as np
def fuse(P, w):
    """Weighted late fusion over AVAILABLE modalities. P: {modality: prob vector}. Missing modalities are simply skipped."""
    tot = sum(w[m] for m in P); return sum(w[m] * np.asarray(p) for m, p in P.items()) / tot
