"""Independent certificates for the unit-stretch quadratic program and cubic.

Only integer generator rows and integer intersection coefficients are trusted.
A floating LP proposes an initial active set. Acceptance uses only exact arithmetic.
"""
import math
from fractions import Fraction
import numpy as np


def exact_certificate(rows, approximate):
    from flint import fmpq, fmpz_mat
    from scipy.optimize import linprog
    r = np.asarray(rows, dtype=np.int64)
    assert np.array_equal(r, rows)
    # A linear objective close to the optimum normal frequently identifies the
    # supporting rows. A wrong guess only costs further active-set iterations.
    lp = linprog(np.asarray(approximate)/max(1, max(abs(approximate))),
                 A_ub=-r, b_ub=-np.ones(len(r)), bounds=(None, None), method='highs-ds')
    support = list(map(int, np.flatnonzero(lp.ineqlin.marginals < -1e-10))) if lp.success else []
    weights = [fmpq(0) for _ in support]
    # Drop unnecessary constraints along a dual feasible segment. When adding
    # a dependent row, first use its exact dependency to eliminate an old one.
    for _ in range(2000):
        if support:
            a = fmpz_mat(r[support].tolist())
            gram = a * a.transpose()
            try:
                trial = list(gram.solve(fmpz_mat([[1]] * len(support))).entries())
            except ZeroDivisionError:
                if all(w == 0 for w in weights):
                    support, weights = [], []
                    continue
                old = fmpz_mat(r[support[:-1]].tolist())
                last = fmpz_mat([r[support[-1]].tolist()])
                coef = (old * old.transpose()).solve(old * last.transpose()).entries()
                t, drop = min((w/c, i) for i, (w, c) in enumerate(zip(weights, coef)) if c > 0)
                weights = [w - t*c for w, c in zip(weights, coef)] + [t]
                del support[drop], weights[drop]
                continue
            if any(w < 0 for w in trial):
                t, drop = min((w/(w-v), i) for i, (w, v) in enumerate(zip(weights, trial)) if v < 0)
                weights = [w+t*(v-w) for w, v in zip(weights, trial)]
                del support[drop], weights[drop]
                continue
            weights = trial
        denom = math.lcm(*(int(w.denominator) for w in weights))
        mult = [int(w * denom) for w in weights]
        numer = np.asarray(mult, dtype=object) @ r[support].astype(object)
        idx = int(np.argmin(r @ np.array([int(x)/denom for x in numer])))
        if int(r[idx] @ numer) >= denom:
            values = r.astype(object) @ numer
            idx = int(np.argmin(values))
            if values[idx] >= denom:
                return dict(denominator=denom, tip=list(map(int, numer)),
                            support=support, multipliers=mult)
        assert idx not in support
        support.append(idx)
        weights.append(fmpq(0))
    raise RuntimeError('No certificate found')


def verify(rows, triples, cert):
    """Verify primal/dual feasibility, complementary slackness and the cubic."""
    rows = np.asarray(rows, dtype=object)
    d, x = cert['denominator'], np.asarray(cert['tip'], dtype=object)
    a, y = cert['support'], np.asarray(cert['multipliers'], dtype=object)
    assert d > 0 and min(y) >= 0 and len(set(a)) == len(a)
    assert min(a) >= 0 and max(a) < len(rows)
    assert np.array_equal(y @ rows[a], x)
    assert np.all(rows[a] @ x == d)
    assert np.all(rows @ x >= d)
    value = 0
    for i,j,k,v in triples:
        assert 0 <= i <= j <= k < len(x)
        multiplicity = (1,3,6)[len({i,j,k})-1]
        value += multiplicity * int(v) * int(x[i]) * int(x[j]) * int(x[k])
    assert value > 0
    return Fraction(value, 6 * d**3)
