"""Single-threaded binary L2 fit for the frozen piDIA calibration design.

The specialization bypasses estimator and optimizer callback overhead. Both
private kernels are version-locked. Validation uses stock LogisticRegression.
"""
import numpy as np
import scipy
import sklearn

_VERSIONS = ('2.5.2', '1.18.1', '1.9.1')
_PINNED = (np.__version__, scipy.__version__, sklearn.__version__) == _VERSIONS
if _PINNED:
    try:
        from scipy.linalg.lapack import HAS_ILP64
        from scipy.optimize._lbfgsb import setulb
        from sklearn._loss.loss import HalfBinomialLoss
        _loss_gradient = HalfBinomialLoss().closs.loss_gradient
        _INT = np.int64 if HAS_ILP64 else np.int32
    except (ImportError, AttributeError):
        _PINNED = False


def _stock(design, labels, weights, C):
    from sklearn.linear_model import LogisticRegression
    fit = LogisticRegression(solver='lbfgs', tol=1e-8, max_iter=3000, C=C)
    fit.fit(design, labels, sample_weight=weights)
    if fit.n_iter_[0] >= 3000:
        raise RuntimeError('Logistic fitting did not converge')
    return fit.coef_[0].copy(), float(fit.intercept_[0]), int(fit.n_iter_[0])


def fast_fit(design, labels, weights, C):
    """Return 1-D coefficients, scalar intercept and iterations for 0/1 data."""
    if not _PINNED:
        return _stock(design, labels, weights, C)
    X = np.ascontiguousarray(design, dtype=np.float64)
    y = np.ascontiguousarray(labels, dtype=np.float64)
    sw = np.ascontiguousarray(weights, dtype=np.float64)
    if (X.ndim != 2 or y.shape != (len(X),) or sw.shape != y.shape or
            not np.isfinite(C) or C <= 0 or not np.isfinite(X).all() or
            not np.isfinite(sw).all() or (sw < 0).any() or
            not ((y == 0) | (y == 1)).all() or not (0 < y.sum() < len(y))):
        raise ValueError('Expected a finite dense binary calibration problem')
    total = sw.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Invalid sample weights')
    penalty = 1.0 / (C * float(total))
    xt = X.T
    n = X.shape[1] + 1
    m = 10
    # Workspace sizes for the SciPy 1.18.1 setulb binding, all bounds disabled.
    x = np.zeros(n)
    cost = np.array(0.0)
    grad = np.zeros(n)
    task = np.zeros(2, dtype=_INT)
    scratch = np.zeros((2*m + 5)*n + 11*m*m + 8*m)
    integers = np.zeros(3*n, dtype=_INT)
    state = (np.zeros(4, _INT), np.zeros(44, _INT), np.zeros(29), 50, np.zeros(2, _INT))
    solver_args = (m, x, np.zeros(n), np.zeros(n), np.zeros(n, _INT),
                   cost, grad, 64., 1.e-8, scratch, integers, task, *state)
    per_loss = np.empty_like(y)
    per_grad = np.empty_like(y)
    coef = x[:-1]
    iterations = evaluations = 0
    while True:
        setulb(*solver_args)
        flag = task[0]
        if flag == 3:
            # Preserve the reduction order used by LinearModelLoss.loss_gradient.
            prediction = X @ coef + x[-1]
            _loss_gradient(y, prediction, sw, per_loss, per_grad, 1)
            cost[...] = per_loss.sum() / total + 0.5 * penalty * (coef @ coef)
            per_grad /= total
            grad[:-1] = xt @ per_grad + penalty * coef
            grad[-1] = per_grad.sum()
            evaluations += 1
        elif flag == 1:
            iterations += 1
            if iterations >= 3000 or evaluations > 15000:
                break
        elif flag == 4 and np.isfinite(x).all():
            return coef.copy(), float(x[-1]), iterations
        else:
            break
    # Let scikit-learn handle a line-search failure with its own diagnostics.
    return _stock(X, y, sw, C)
