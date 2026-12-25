"""TimeXer (Wang et al., NeurIPS 2024) in Keras, with an optional physics-guided output.

TimeXer treats the target (endogenous) series and the outside (exogenous) variables differently:
- the past target series is cut into patches, one token per patch, plus one learnable global token;
- each exogenous variable becomes ONE token (its whole window embedded at once);
- self-attention runs over the patch tokens and the global token;
- the global token then reads the exogenous tokens through cross-attention.

Physics-guided output (our change): for solar, the model does not predict power directly. It predicts
a clear-sky fraction f in [0, 1.3] for each quantile, and power = cap * f, where cap is the physics
estimate of clear-sky output for that hour. So power is exactly 0 at night and the quantiles are
always ordered (q10 <= q50 <= q90).
"""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

QUANTILES = (0.1, 0.5, 0.9)


def pinball_loss(y, p):
    q = tf.constant(QUANTILES, dtype=p.dtype)
    e = tf.expand_dims(y, -1) - p
    # mean over the three quantiles only, so Keras can apply a weight to each sample and hour
    return tf.reduce_mean(tf.maximum(q * e, (q - 1) * e), axis=-1)


class GlobalToken(tf.keras.layers.Layer):
    """Prepends one learnable token to the patch tokens."""

    def build(self, shape):
        self.tok = self.add_weight(name="glb", shape=(1, 1, shape[-1]), initializer="random_normal")

    def call(self, x):
        b = tf.shape(x)[0]
        return tf.concat([x, tf.tile(self.tok, [b, 1, 1])], axis=1)


class PositionEmbedding(tf.keras.layers.Layer):
    def build(self, shape):
        self.pos = self.add_weight(name="pos", shape=(1, shape[1], shape[2]), initializer="random_normal")

    def call(self, x):
        return x + self.pos


class PhysicsQuantiles(tf.keras.layers.Layer):
    """Raw outputs (B, H, 3) -> ordered clear-sky fractions -> power = cap * fraction."""

    def call(self, z, cap):
        f50 = 1.3 * tf.sigmoid(z[..., 1])
        f10 = f50 * tf.sigmoid(z[..., 0])
        f90 = f50 + 0.5 * tf.sigmoid(z[..., 2])
        f = tf.stack([f10, f50, f90], axis=-1)
        return f * tf.expand_dims(cap, -1)


class SortedQuantiles(tf.keras.layers.Layer):
    """Plain output: q50 free, q10 below it and q90 above it by a non-negative gap."""

    def call(self, z):
        q50 = z[..., 1]
        return tf.stack([q50 - tf.nn.softplus(z[..., 0]), q50, q50 + tf.nn.softplus(z[..., 2])], axis=-1)


def build(lookback: int, horizon: int, n_exo: int, patch: int = 6, d: int = 32, heads: int = 4,
          blocks: int = 2, dropout: float = 0.1, physics: bool = True) -> tf.keras.Model:
    n_patch = lookback // patch
    endo = tf.keras.Input((lookback,), name="endo")
    exo = tf.keras.Input((n_exo, lookback + horizon), name="exo")
    cap = tf.keras.Input((horizon,), name="cap")

    x = tf.keras.layers.Reshape((n_patch, patch))(endo)
    x = PositionEmbedding()(tf.keras.layers.Dense(d)(x))
    x = GlobalToken()(x)                                   # (B, P+1, d); the last token is global
    v = tf.keras.layers.Dense(d)(exo)                      # (B, V, d): one token per exogenous variable

    for _ in range(blocks):
        a = tf.keras.layers.MultiHeadAttention(heads, d // heads, dropout=dropout)(x, x)
        x = tf.keras.layers.LayerNormalization()(x + a)
        g = x[:, -1:, :]
        c = tf.keras.layers.MultiHeadAttention(heads, d // heads, dropout=dropout)(g, v)
        g = tf.keras.layers.LayerNormalization()(g + c)
        x = tf.keras.layers.Concatenate(axis=1)([x[:, :-1, :], g])
        f = tf.keras.layers.Dense(2 * d, activation="gelu")(x)
        f = tf.keras.layers.Dropout(dropout)(tf.keras.layers.Dense(d)(f))
        x = tf.keras.layers.LayerNormalization()(x + f)

    h = tf.keras.layers.Flatten()(x)
    h = tf.keras.layers.Dropout(dropout)(h)
    z = tf.keras.layers.Reshape((horizon, 3))(tf.keras.layers.Dense(horizon * 3)(h))
    out = PhysicsQuantiles()(z, cap) if physics else SortedQuantiles()(z)
    return tf.keras.Model([endo, exo, cap], out)


def windows(series: np.ndarray, exo: np.ndarray, cap: np.ndarray, starts: np.ndarray, lookback: int, horizon: int):
    """Cut arrays (T,), (T, V), (T,) into samples starting at forecast time t (first forecast hour)."""
    E = np.stack([series[t - lookback:t] for t in starts])
    X = np.stack([exo[t - lookback:t + horizon].T for t in starts])
    C = np.stack([cap[t:t + horizon] for t in starts])
    Y = np.stack([series[t:t + horizon] for t in starts])
    return E, X, C, Y
