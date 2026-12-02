"""Learned residual vector quantization of sorted positive portfolio weights.

The caller groups rows by their number of positive positions ``s``. This module
has no ticker, pool, or true-support input. Every decoder argument is either
discrete indices or frozen model state. Each residual stage reserves index 0
for the zero vector; the remaining entries are learned weighted Lloyd means.

Set OPENBLAS_NUM_THREADS=1 / OMP_NUM_THREADS=1 *before importing NumPy* in the
training process. No SciPy, neural runtime, GPU, or external service is needed.

Public API:
    codebooks, trace = train_rvq(X, mass, entries=256, stages=6, ...)
    codes = encode_shapes(X, codebooks, transform='identity', stages=None)
    rebuilt = decode_shapes(codes, codebooks, transform='identity')

``codebooks`` has shape [stages, entries, s]. Save the transform string alongside
it: identity and sqrt checkpoints are not interchangeable. A prefix of stages
is a complete codec, not a sequence of portfolio time steps.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np


def _weights(X, *, nonempty=False):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] < 1 or (nonempty and not len(X)):
        raise ValueError('SHAPES_MUST_BE_N_BY_POSITIVE_S')
    if not np.isfinite(X).all() or (X <= 0).any():
        raise ValueError('SHAPES_MUST_BE_FINITE_STRICTLY_POSITIVE')
    if (np.abs(X.sum(axis=1) - 1.) > 1e-8).any():
        raise ValueError('SHAPES_MUST_SUM_TO_ONE')
    if (X[:, 1:] > X[:, :-1] + 1e-14).any():
        raise ValueError('SHAPES_MUST_BE_DESCENDING')
    return X


def _transform(X, transform):
    if transform == 'identity':
        return X.copy()
    if transform == 'sqrt':
        return np.sqrt(X)
    raise ValueError('TRANSFORM_MUST_BE_IDENTITY_OR_SQRT')


def _books(codebooks):
    B = np.asarray(codebooks, dtype=np.float64)
    if B.ndim != 3 or min(B.shape) < 1 or not np.isfinite(B).all():
        raise ValueError('INVALID_CODEBOOKS')
    if (B[:, 0, :] != 0).any():
        raise ValueError('CODEBOOK_INDEX_ZERO_MUST_BE_ZERO_RESIDUAL')
    return B


def _nearest(X, centers, batch=2048):
    """Exact batched squared-L2 assignments, deterministic smallest-ID ties."""
    labels = np.empty(len(X), dtype=np.int64)
    errors = np.empty(len(X), dtype=np.float64)
    center_norm = np.einsum('ij,ij->i', centers, centers)
    for begin in range(0, len(X), batch):
        x = X[begin:begin + batch]
        distances = np.einsum('ij,ij->i', x, x)[:, None] + center_norm[None]
        distances -= 2. * (x @ centers.T)
        np.maximum(distances, 0., out=distances)
        ids = np.argmin(distances, axis=1)
        labels[begin:begin + len(x)] = ids
        # Recompute the selected residual directly to avoid cancellation in
        # tiny late-stage distances; comparisons above remain deterministic.
        difference = x - centers[ids]
        errors[begin:begin + len(x)] = np.einsum('ij,ij->i', difference, difference)
    return labels, errors


def _initialize(X, mass, entries, rng):
    """Weighted D-squared initialization with the exact-zero code retained."""
    centers = np.zeros((entries, X.shape[1]), dtype=np.float64)
    if entries == 1:
        return centers
    best = np.einsum('ij,ij->i', X, X)
    if float(mass @ best) <= 1e-30:
        return centers
    # The first trainable center is already a learned distribution statistic.
    centers[1] = np.sum(X * mass[:, None], axis=0) / mass.sum()
    delta = X - centers[1]
    best = np.minimum(best, np.einsum('ij,ij->i', delta, delta))
    for j in range(2, entries):
        probability = mass * best
        total = probability.sum()
        if total <= 1e-30:
            break
        index = int(rng.choice(len(X), p=probability / total))
        centers[j] = X[index]
        delta = X - centers[j]
        best = np.minimum(best, np.einsum('ij,ij->i', delta, delta))
    return centers


def _lloyd(X, mass, entries, iterations, rng):
    centers = _initialize(X, mass, entries, rng)
    history = []
    updates = 0
    for iteration in range(iterations + 1):
        ids, errors = _nearest(X, centers)
        objective = float(mass @ errors / mass.sum())
        history.append(objective)
        if iteration == iterations or objective <= 1e-28:
            break
        if len(history) > 1 and objective > history[-2] + max(1e-15, history[-2] * 1e-8):
            raise ArithmeticError('WEIGHTED_LLOYD_OBJECTIVE_INCREASED')
        counts = np.bincount(ids, weights=mass, minlength=entries)
        sums = np.zeros_like(centers)
        for coordinate in range(X.shape[1]):
            sums[:, coordinate] = np.bincount(ids, weights=mass * X[:, coordinate], minlength=entries)
        occupied = counts > 0
        occupied[0] = False
        candidate = centers.copy()
        candidate[occupied] = sums[occupied] / counts[occupied, None]
        # Empty entries have no old assignments. Placing them on the largest
        # weighted-error examples cannot worsen the preceding assignment loss.
        empty = np.flatnonzero((counts == 0) & (np.arange(entries) != 0))
        hardest = np.argsort(-(mass * errors), kind='stable')
        for j, row in zip(empty, hardest):
            if errors[row] <= 1e-28:
                break
            candidate[j] = X[row]
        candidate[0] = 0.
        change = float(np.max(np.abs(candidate - centers)))
        centers = candidate
        updates += 1
        if change <= 1e-13:
            ids, errors = _nearest(X, centers)
            history.append(float(mass @ errors / mass.sum()))
            break
    ids, errors = _nearest(X, centers)
    return centers, ids, errors, history, updates


def train_rvq(X, mass, entries=256, stages=6, iterations=16, seed=20261112,
              transform='identity', progress=None):
    """Fit shared shape codebooks using only supplied training weights.

    Returns ``(np.float64[stages, entries, s], trace_dict)``. ``mass`` specifies
    training importance; zero-mass rows do not affect fitting. ``progress``, if
    supplied, is called with a dictionary after each completed residual stage.
    """
    X = _weights(X, nonempty=True)
    mass = np.asarray(mass, dtype=np.float64)
    if mass.shape != (len(X),) or not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0:
        raise ValueError('INVALID_TRAINING_MASS')
    if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) for v in [entries, stages, iterations]):
        raise ValueError('TRAINING_COUNTS_MUST_BE_INTEGERS')
    if entries < 2 or stages < 1 or iterations < 0:
        raise ValueError('INVALID_TRAINING_COUNTS')
    positive = mass > 0
    source = _transform(X[positive], transform)
    fit_mass = mass[positive].copy()
    fit_mass /= fit_mass.sum()
    residual = source.copy()
    rng = np.random.default_rng(seed)
    codebooks = np.zeros((stages, entries, X.shape[1]), dtype=np.float64)
    trace = {'algorithm': 'weighted_Lloyd_residual_VQ', 'transform': transform,
             'training_rows': len(X), 'positive_mass_rows': int(positive.sum()),
             'positive_coordinates': X.shape[1], 'entries': entries,
             'stages': stages, 'iterations_per_stage': iterations, 'seed': int(seed),
             'zero_residual_index': 0, 'stages_trace': []}
    started = time.monotonic()
    for stage in range(stages):
        centers, ids, errors, history, updates = _lloyd(residual, fit_mass, entries, iterations, rng)
        codebooks[stage] = centers
        residual -= centers[ids]
        counts = np.bincount(ids, minlength=entries)
        info = {'stage': stage + 1, 'weighted_squared_error': float(fit_mass @ errors),
                'lloyd_objective': history, 'mean_updates': updates,
                'used_entries': int((counts > 0).sum()), 'zero_code_rows': int(counts[0]),
                'elapsed_seconds': time.monotonic() - started}
        trace['stages_trace'].append(info)
        if progress is not None:
            progress(dict(info))
    trace['elapsed_seconds'] = time.monotonic() - started
    return codebooks, trace


def encode_shapes(X, codebooks, transform='identity', stages: Optional[int] = None):
    """Return a complete prefix of residual indices [n, selected_stages]."""
    X = _weights(X)
    B = _books(codebooks)
    if X.shape[1] != B.shape[2]:
        raise ValueError('SHAPE_CODEBOOK_DIMENSION_MISMATCH')
    count = len(B) if stages is None else stages
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or not 1 <= count <= len(B):
        raise ValueError('INVALID_STAGE_PREFIX')
    residual = _transform(X, transform)
    result = np.empty((len(X), count), dtype=np.int64)
    for stage in range(count):
        ids, _ = _nearest(residual, B[stage])
        result[:, stage] = ids
        residual -= B[stage, ids]
    return result


def project_shapes(values, floor=1e-12):
    """Euclidean projection to a descending simplex with a positive floor.

    Sorting is part of the shape contract. The caller's independently decoded
    relative-position order determines where these sorted weights are placed.
    No source weights or source support are consulted here.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError('INVALID_RECONSTRUCTION_VALUES')
    s = values.shape[1]
    if not np.isfinite(floor) or floor <= 0 or floor * s >= 1:
        raise ValueError('INVALID_POSITIVE_FLOOR')
    if not len(values):
        return values.copy()
    ordered = np.sort(values, axis=1)[:, ::-1]
    shifted = ordered - floor
    cumulative = np.cumsum(shifted, axis=1) - (1. - s * floor)
    ranks = np.arange(1, s + 1, dtype=np.float64)[None]
    active = shifted - cumulative / ranks > 0
    rho = active.sum(axis=1) - 1
    theta = cumulative[np.arange(len(values)), rho] / (rho + 1)
    out = np.maximum(shifted - theta[:, None], 0.) + floor
    # Roundoff correction preserves the simplex and positivity.
    out /= out.sum(axis=1, keepdims=True)
    return out


def decode_shapes(indices, codebooks, transform='identity', floor=1e-12):
    """Decode using discrete indices + frozen codebooks only.

    Accepts any nonempty prefix of stages, including combinations that never
    appeared during training. Every valid code yields a positive sorted simplex.
    """
    B = _books(codebooks)
    indices = np.asarray(indices)
    if indices.ndim != 2 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError('CODES_MUST_BE_INTEGER_MATRIX')
    if not 1 <= indices.shape[1] <= B.shape[0] or (indices < 0).any() or (indices >= B.shape[1]).any():
        raise ValueError('CODE_STAGE_OR_ENTRY_OUT_OF_RANGE')
    values = np.zeros((len(indices), B.shape[2]), dtype=np.float64)
    for stage in range(indices.shape[1]):
        values += B[stage, indices[:, stage]]
    if transform == 'sqrt':
        values = np.maximum(values, 0.) ** 2
    elif transform != 'identity':
        raise ValueError('TRANSFORM_MUST_BE_IDENTITY_OR_SQRT')
    return project_shapes(values, floor=floor)


def reconstruct(X, codebooks, transform='identity', stages=None, floor=1e-12):
    return decode_shapes(encode_shapes(X, codebooks, transform=transform, stages=stages),
                         codebooks, transform=transform, floor=floor)


def _self_test():
    import unittest

    class ShapeTests(unittest.TestCase):
        def test_prefixes_and_finite_simplex(self):
            rng = np.random.default_rng(42)
            for s in [1, 3, 7]:
                x = np.sort(rng.dirichlet(np.full(s, .5), size=96), axis=1)[:, ::-1]
                for transform in ['identity', 'sqrt']:
                    books, trace = train_rvq(x, np.ones(len(x)), entries=16, stages=3,
                                             iterations=5, seed=44, transform=transform)
                    self.assertEqual(books.shape, (3, 16, s))
                    self.assertTrue(np.all(books[:, 0] == 0))
                    errors = [r['weighted_squared_error'] for r in trace['stages_trace']]
                    self.assertTrue(all(b <= a + 1e-12 for a, b in zip(errors, errors[1:])))
                    for prefix in [1, 2, 3]:
                        codes = encode_shapes(x, books, transform, stages=prefix)
                        y = decode_shapes(codes, books, transform)
                        self.assertEqual(codes.shape, (len(x), prefix))
                        self.assertTrue(np.isfinite(y).all() and (y > 0).all())
                        np.testing.assert_allclose(y.sum(1), 1., atol=1e-12)
                        self.assertTrue((y[:, 1:] <= y[:, :-1] + 1e-14).all())
                        np.testing.assert_array_equal(y, reconstruct(x, books, transform, prefix))
                    if s == 1:
                        np.testing.assert_array_equal(y, np.ones_like(y))
                        np.testing.assert_allclose(y, x, atol=1e-15, rtol=0.)
                    arbitrary = rng.integers(16, size=(32, 3))
                    z = decode_shapes(arbitrary, books, transform)
                    self.assertTrue((z > 0).all())
                    np.testing.assert_allclose(z.sum(1), 1., atol=1e-12)

        def test_invalid_and_empty_batches(self):
            x = np.array([[.8, .2], [.6, .4]])
            books, _ = train_rvq(x, np.ones(2), entries=4, stages=2, iterations=2)
            for invalid in [np.array([[0., 1.]]), np.array([[.2, .8]]), np.array([[.6, .3]]), np.array([[np.nan, .2]])]:
                with self.assertRaises(ValueError):
                    encode_shapes(invalid, books)
            for invalid in [np.array([[4, 0]]), np.array([[-1, 0]]), np.array([[1., 0.]]), np.empty((2, 0), int)]:
                with self.assertRaises(ValueError):
                    decode_shapes(invalid, books)
            with self.assertRaises(ValueError):
                train_rvq(x, np.zeros(2))
            empty = encode_shapes(np.empty((0, 2)), books)
            self.assertEqual(decode_shapes(empty, books).shape, (0, 2))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ShapeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    _self_test()
