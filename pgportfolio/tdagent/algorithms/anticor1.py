from ..tdagent import TDAgent
import numpy as np


def anticor_update(data, last_b, w):
    """One Anticor_w step (Borodin, El-Yaniv and Gogan, 2004).

    Compares the log-relatives of the last two windows of length ``w``
    (``LX1`` = periods T-2w..T-w-1, ``LX2`` = T-w..T-1). Asset i transfers
    wealth to asset j when i did better than j in the recent window
    (``mu2[i] > mu2[j]``, i != j) and i's earlier window is positively correlated with
    j's recent window; the claim is that correlation plus the negative parts of
    the two auto-correlations.

    :param data: price relatives, shape (periods, assets)
    :param last_b: current (post-price-move) weights of this expert
    :param w: window length
    """
    T, N = data.shape
    b = np.array(last_b, dtype=float)
    if T < 2 * w or w < 2:
        return b

    LX1 = np.log(data[T - 2 * w:T - w, :])
    LX2 = np.log(data[T - w:T, :])
    mu1 = LX1.mean(axis=0)
    mu2 = LX2.mean(axis=0)
    n_LX1 = LX1 - mu1
    n_LX2 = LX2 - mu2
    std1 = np.sqrt(np.sum(n_LX1 ** 2, axis=0) / (w - 1))
    std2 = np.sqrt(np.sum(n_LX2 ** 2, axis=0) / (w - 1))
    m_cov = n_LX1.T.dot(n_LX2) / (w - 1)
    denom = np.outer(std1, std2)
    # an asset whose price did not move (e.g. a suspended stock, relative 1)
    # has zero variance: its correlations are set to 0 instead of 0/0 = NaN
    m_corr = np.divide(m_cov, denom, out=np.zeros((N, N)), where=denom > 0)

    # claim i -> j only for i != j with mu2[i] > mu2[j] (strict, as in the
    # paper). With ">=" every asset also claimed against itself, which
    # diluted its real transfers to other assets.
    s12 = (mu2[:, None] > mu2[None, :]) & (m_corr > 0)
    np.fill_diagonal(s12, False)
    diag = np.diag(m_corr)
    claim = m_corr + np.maximum(0, -diag)[:, None] + np.maximum(0, -diag)[None, :]
    claim = np.where(s12, claim, 0.0)

    total = claim.sum(axis=1)
    transfer = np.divide(b[:, None] * claim, total[:, None],
                         out=np.zeros((N, N)), where=total[:, None] > 0)
    # inflow minus outflow
    b = b + transfer.sum(axis=0) - transfer.sum(axis=1)
    b = np.maximum(b, 0.0)
    return b / b.sum()


class ANTICOR1(TDAgent):
    '''Anticor (BAH over Anticor_w experts, w = 2..window).

    Reference:
        A. Borodin, R. El-Yaniv, V. Gogan. Can we learn to beat the best stock,
        JAIR 21 (2004).
    '''
    def __init__(self, window=30, exp_w=None):
        super(ANTICOR1, self).__init__()
        if window < 3:
            raise ValueError('window must be >= 3')
        self.window = window
        self.exp_ret = np.ones(window - 1)
        self.exp_w = exp_w

    def decide_by_history(self, x, last_b):
        self.record_history(x)
        n, m = self.history.shape

        if self.exp_w is None:
            self.exp_w = np.ones((self.window - 1, m)) / m
        else:
            # credit every expert with the return of the portfolio it actually
            # held over the latest period, BEFORE recomputing it. (The original
            # code credited the freshly updated weights with the relative they
            # had just been fitted to, and combined the experts with wealth that
            # was one period stale.)
            x_last = self.history[-1, :]
            r = self.exp_w.dot(x_last)
            self.exp_ret *= r
            self.exp_ret /= self.exp_ret.sum()
            # Anticor transfers wealth out of the CURRENT portfolio, i.e. the
            # holdings after the latest price move (as ANTICOR2 already did)
            self.exp_w = self.exp_w * x_last / r[:, None]

        for k in range(1, self.window):
            self.exp_w[k - 1, :] = anticor_update(self.history, self.exp_w[k - 1, :], k + 1)

        return self.exp_ret.dot(self.exp_w) / self.exp_ret.sum()
