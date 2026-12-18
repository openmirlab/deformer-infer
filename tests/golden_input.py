"""Deterministic, licence-free golden input: synthesized music-like stereo signal.

Pure numpy arithmetic (no RNG state): decaying harmonic notes, a bass line, a
hashed-noise hi-hat, then digital silence, so the model produces non-trivial
stems and the padded tail/silence regime is covered.
Reads: numpy, torch.
"""
import numpy as np
import torch

SR = 44100


def _hash_noise(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    return (np.modf(np.sin(i * 12.9898) * 43758.5453)[0] * 2.0) - (np.sign(np.sin(i * 12.9898)))


def golden_mix(seconds: float = 9.0, silent_tail: float = 1.5):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = np.zeros((2, n))
    for k, (f0, start) in enumerate([(261.63, 0.0), (329.63, 1.0), (392.0, 2.0), (523.25, 3.5), (440.0, 5.0)]):
        env = np.where(t >= start, np.exp(-(t - start) * 1.5), 0.0)
        note = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 6)) * env * 0.15
        x[k % 2] += note
        x[1 - k % 2] += 0.6 * note
    bass = 0.25 * np.sin(2 * np.pi * 55 * t * (1 + 0.5 * (t % 2 > 1)))
    hat = 0.08 * _hash_noise(n) * ((t * 4) % 1 < 0.03)
    x += bass + hat
    x[:, int((seconds - silent_tail) * SR):] = 0.0
    return torch.from_numpy(x.astype(np.float32)), SR
