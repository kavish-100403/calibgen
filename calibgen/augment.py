"""B1: classical (non-generative) EEG augmentation from the k calibration trials.

Each synthetic trial = segment recombination (S&R, Lotte 2015: 8 time segments,
each copied from a random same-class trial) followed by a small random time
shift, amplitude scaling and additive Gaussian noise.
"""
import numpy as np


def classical_augment(X, y, n_per_class, rng, n_seg=8, max_shift=12,
                      scale=(0.9, 1.1), noise=0.1):
    T = X.shape[-1]
    bounds = np.linspace(0, T, n_seg + 1).astype(int)
    sd = X.std()
    Xs, ys = [], []
    for c in np.unique(y):
        Xc = X[y == c]
        for _ in range(n_per_class):
            src = rng.integers(0, len(Xc), n_seg)
            x = np.concatenate([Xc[s, :, a:b] for s, a, b in zip(src, bounds[:-1], bounds[1:])], -1)
            x = np.roll(x, rng.integers(-max_shift, max_shift + 1), axis=-1)
            x = x * rng.uniform(*scale) + rng.normal(0, noise * sd, x.shape)
            Xs.append(x.astype(np.float32))
            ys.append(c)
    return np.stack(Xs), np.array(ys)
