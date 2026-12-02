"""Closed-form maps between two models' key spaces (numpy only).

Rows are facts. A = donor keys (n, dA), B = recipient keys (n, dB).
The map is z_B_hat = mu_B + s * R (z_A - mu_A) with R = U V^T from the SVD of B~^T A~
(orthogonal Procrustes, semi-orthogonal when dA != dB) and s = ||B~||_F / ||A~||_F.
"""
import json
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


class Map:
    def __init__(self, mu_a, mu_b, R, s, Pa=None, Pb=None):
        self.mu_a, self.mu_b, self.R, self.s, self.Pa, self.Pb = mu_a, mu_b, R, s, Pa, Pb

    def __call__(self, za):
        c = za - self.mu_a
        if self.Pa is not None:  # compressed: only the top-k donor PCs survive
            c = c @ self.Pa.T
        m = self.s * c @ self.R.T
        if self.Pb is not None:  # the rest of the recipient PCs stay at the training mean
            m = m @ self.Pb
        return self.mu_b + m


def procrustes(A, B):
    mu_a, mu_b = A.mean(0), B.mean(0)
    Ac, Bc = A - mu_a, B - mu_b
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    return Map(mu_a, mu_b, U @ Vt, np.linalg.norm(Bc) / np.linalg.norm(Ac))


def as_is(A, B):
    """No translation: same means and scale, donor dimension i pasted into recipient dimension i."""
    m = procrustes(A, B)
    return Map(m.mu_a, m.mu_b, np.eye(*m.R.shape), m.s)


def random_rotation(A, B, seed=0):
    """Control: same means and scale, random semi-orthogonal R."""
    m = procrustes(A, B)
    rng = np.random.default_rng(seed)
    U, _, Vt = np.linalg.svd(rng.standard_normal(m.R.shape), full_matrices=False)
    return Map(m.mu_a, m.mu_b, U @ Vt, m.s)


def shuffled(A, B, seed=0):
    """Control: Procrustes fit on mismatched pairs."""
    rng = np.random.default_rng(seed)
    return procrustes(A[rng.permutation(len(A))], B)


def pcs(X, k):
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:k]


def compressed(A, B, k):
    """Procrustes on each model's top-k principal components (fit on the training keys)."""
    Pa, Pb = pcs(A, k), pcs(B, k)
    mu_a, mu_b = A.mean(0), B.mean(0)
    ca, cb = (A - mu_a) @ Pa.T, (B - mu_b) @ Pb.T
    U, _, Vt = np.linalg.svd(cb.T @ ca, full_matrices=False)
    return Map(mu_a, mu_b, U @ Vt, np.linalg.norm(cb) / np.linalg.norm(ca), Pa, Pb)


def nn_top1(mapped, B):
    """Fraction of mapped donor keys whose nearest recipient key (cosine, centered) is their own subject."""
    mu = B.mean(0)
    x = mapped - mu
    y = B - mu
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    return float((np.argmax(x @ y.T, 1) == np.arange(len(B))).mean())


def load_keys(tag):
    return np.load(os.path.join(DATA, f"keys_{tag}.npy")).astype(np.float32)


def load_recall(tag):
    with open(os.path.join(DATA, f"recall_{tag}.json")) as f:
        return {r["id"]: r for r in json.load(f)}
