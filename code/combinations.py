"""Fixed equal-weight rank combinations; no candidate gates or within-batch fits.

All inputs are probabilities and features produced by the existing paid-label
pipeline. The acquisition API has no validation data or hidden labels.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import pairwise_distances
from acquisition_math import expected_score_vectors

METHODS = ('margin_coreset', 'gain_herding', 'gain_coreset')


def percentile_rank(values):
    """Ascending average ranks in [0,1]; all ties and singleton return 0.5."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Acquisition ranks require finite scores')
    if len(values) == 1:
        return np.full(1, 0.5)
    return (rankdata(values, method='average') - 1) / (len(values) - 1)


def herding_state(p, Xc, Xl):
    """Identical target universe, kernel, radius and weights to retained UHerding."""
    X = np.vstack([Xl, Xc])
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(norm > 0, norm, 1)
    nl = len(Xl)
    d2 = pairwise_distances(X, metric='sqeuclidean')
    positive = d2[:nl, :nl][np.triu_indices(nl, 1)]
    positive = positive[positive > 1e-24]
    radius2 = float(positive.min()) if len(positive) else 1.
    kernel = np.exp(-d2 / radius2)
    q = np.sort(p.mean(0), axis=1)
    uncertainty = np.r_[np.zeros(nl), 1 - (q[:, -1] - q[:, -2])]
    covered = kernel[:nl].max(0) if nl else np.zeros(len(X))
    return kernel[nl:], uncertainty, covered, radius2


def acquire(method, p, ref, b, rng, Xc, Xl):
    if method not in METHODS:
        raise ValueError(method)
    n = len(Xc)
    if not 0 < b <= n or len(Xl) == 0:
        raise ValueError('A positive batch and nonempty paid labelled set are required')
    q = np.sort(p.mean(0), axis=1)
    static = (1 - (q[:, -1] - q[:, -2]) if method == 'margin_coreset'
              else expected_score_vectors(p, ref, 'mse').mean(1))
    if method == 'gain_herding':
        kernel, weights, covered, radius2 = herding_state(p, Xc, Xl)
    else:
        distance2 = pairwise_distances(Xc, Xl, metric='sqeuclidean').min(1)
    # Fixed seeded priorities resolve exact combined-score ties only.
    priorities = rng.random(n)
    available = np.ones(n, dtype=bool)
    selected = []
    trace = []
    for _ in range(b):
        eligible = np.flatnonzero(available)
        dynamic = ((np.maximum(kernel - covered, 0) * weights).mean(1)
                   if method == 'gain_herding' else np.sqrt(distance2))
        # Average ranks are exact half-integers. Compare their unnormalized sum
        # so algebraically equal rank sums cannot be split by floating division.
        rank1 = rankdata(static[eligible], method='average')
        rank2 = rankdata(dynamic[eligible], method='average')
        rank_sum = rank1 + rank2
        if len(eligible) == 1:
            ra = rb = score = np.full(1, 0.5)
        else:
            ra = (rank1 - 1) / (len(eligible) - 1)
            rb = (rank2 - 1) / (len(eligible) - 1)
            score = (rank_sum - 2) / (2 * (len(eligible) - 1))
        at = int(np.lexsort((priorities[eligible], -rank_sum))[0])
        j = int(eligible[at])
        trace.append({'eligible_count': len(eligible), 'candidate_offset': j,
                      'component1': float(static[j]), 'component2': float(dynamic[j]),
                      'rank1': float(ra[at]), 'rank2': float(rb[at]),
                      'score': float(score[at]),
                      'component1_constant': bool(np.ptp(static[eligible]) == 0),
                      'component2_constant': bool(np.ptp(dynamic[eligible]) == 0)})
        selected.append(j)
        available[j] = False
        if method == 'gain_herding':
            covered = np.maximum(covered, kernel[j])
        else:
            distance2 = np.minimum(distance2, ((Xc - Xc[j]) ** 2).sum(1))
    diag = {'adapter': 'fixed equal-weight percentile-rank combination',
            'weights': [0.5, 0.5], 'rank_ties': 'average',
            'tie_break': 'fixed seeded priorities for exact half-integer rank-sum ties',
            'all_remaining_candidates_scored': True, 'within_batch_retraining': False,
            'combination_trace': trace}
    if method == 'gain_herding':
        diag.update(temperature=1., adaptive_radius=float(np.sqrt(radius2)))
    return np.asarray(selected), diag
