from ..tdagent import TDAgent
import numpy as np

class MinVar(TDAgent):
    """ Minimum Variance Portfolio strategy.
    This strategy aims to create a portfolio with the lowest possible risk (variance)
    regardless of expected returns.

    Reference:
        H. Markowitz. Portfolio Selection, 1952.
        The Journal of Finance, Vol. 7, No. 1, pp. 77-91
    """
    def __init__(self, window=30, b=None):
        """
        :param window: Window size for calculating covariance matrix
        :param b: Initial portfolio weights. Default is uniform.
        """
        super(MinVar, self).__init__()
        self.window = window
        self.b = b
        self.history_matrix = None

    def decide_by_history(self, x, last_b):
        """ Calculate new portfolio weights based on minimum variance optimization.
        :param x: input matrix with shape (1, window_size, coin_number+1)
        :param last_b: last portfolio weight vector
        """
        # Get the last relative price vector
        x = self.get_last_rpv(x)
        
        # Initialize b to uniform if not provided
        if self.b is None:
            self.b = np.ones(len(x)) / len(x)
        
        # Record history for covariance calculation
        if self.history_matrix is None:
            self.history_matrix = np.array([x])
        else:
            self.history_matrix = np.vstack((self.history_matrix, x))
            # Keep only the most recent window periods
            if len(self.history_matrix) > self.window:
                self.history_matrix = self.history_matrix[-self.window:]
        
        # Only optimize if we have enough history
        if len(self.history_matrix) >= 2:  # Need at least 2 periods to calculate covariance
            weights = self.optimize_min_variance(self.history_matrix)
            # If the optimisation did not converge, keep the previous weights
            if weights is not None:
                self.b = weights
        
        return self.b
    
    def optimize_min_variance(self, returns):
        """ Long-only weights that minimise the portfolio variance under a
        Ledoit-Wolf shrunk covariance matrix.

        With a 30-day window and more than 30 assets the sample covariance is
        singular, so the plain minimum-variance problem has no unique solution
        and the optimiser jumps between corners of the simplex from one day to
        the next (on the CSI 100 universe: >150% daily turnover). Shrinking
        the correlations towards zero (Ledoit-Wolf intensity) makes the
        problem well posed and leaves it nearly unchanged when there is
        enough data.
        :param returns: matrix of historical price relatives (periods x assets)
        :returns: optimal weights, or None if the problem cannot be solved
        """
        returns = np.asarray(returns, dtype=float)
        # an asset whose price did not move at all in the window (suspended,
        # or not listed yet: its relatives are filled with 1) is not riskless,
        # it is unobserved; it gets no weight
        active = np.var(returns, axis=0) > 1e-12
        if active.sum() == 0:
            return None
        cov = shrunk_cov(returns[:, active])
        # rescale so the objective is O(1): daily variances are ~1e-4, below
        # the solver's default tolerances; the minimiser is unchanged
        scale = np.trace(cov) / cov.shape[0]
        if not np.isfinite(scale) or scale <= 0:
            return None
        w = min_variance_weights(cov / scale)
        if w is None:
            return None
        weights = np.zeros(returns.shape[1])
        weights[active] = w
        return weights


def shrunk_cov(returns):
    """Sample covariance shrunk towards its own diagonal, with the
    Ledoit-Wolf (2004) estimate of the optimal intensity (only the
    correlations are shrunk; every asset keeps its sample variance)."""
    X = np.asarray(returns, dtype=float)
    T, N = X.shape
    X = X - X.mean(axis=0)
    S = X.T.dot(X) / T
    D = np.diag(np.diag(S))
    d2 = np.sum((S - D) ** 2)
    if d2 <= 0:
        return S
    sq = np.sum(X ** 2, axis=1)
    b2 = (np.sum(sq ** 2 - np.sum(X ** 4, axis=1)) / T - d2) / T
    delta = min(max(b2 / d2, 0.0), 1.0)
    return delta * D + (1.0 - delta) * S


def min_variance_weights(cov):
    """argmin b' cov b subject to b >= 0, sum(b) = 1 (quadratic program)."""
    from cvxopt import matrix, solvers
    n = cov.shape[0]
    sol = solvers.qp(matrix(2.0 * cov), matrix(np.zeros(n)), matrix(-np.eye(n)), matrix(np.zeros(n)),
                     matrix(np.ones((1, n))), matrix(1.0), options={'show_progress': False})
    if sol['status'] != 'optimal':
        return None
    w = np.clip(np.ravel(sol['x']), 0.0, None)
    if not np.all(np.isfinite(w)) or w.sum() <= 0:
        return None
    return w / w.sum()
