from ..tdagent import TDAgent
from .pattern import past_windows, log_optimal_weights
import numpy as np


def corn_expert(data, w, rho):
    '''CORN expert: log-optimal weights on the periods that followed past
    windows of length w whose correlation with the latest window is >= rho.'''
    T, N = data.shape
    if T <= w + 1:
        return np.ones(N) / N
    windows, following, latest = past_windows(data, w)
    a = windows - windows.mean(axis=1, keepdims=True)
    b = latest - latest.mean()
    denom = np.sqrt(np.sum(a ** 2, axis=1) * np.sum(b ** 2))
    corr = np.divide(a.dot(b), denom, out=np.full(len(a), -np.inf), where=denom > 0)
    matched = following[corr >= rho]
    if len(matched) == 0:
        return np.ones(N) / N
    return log_optimal_weights(matched)


class CORNU(TDAgent):
    '''CORN-U: correlation-driven nonparametric learning, uniform combination
    of the experts w = 1..K with one correlation threshold rho = c.

    Reference:
        B. Li, S. C. H. Hoi, V. Gopalkrishnan. CORN: Correlation-driven
        nonparametric learning approach for portfolio selection, ACM TIST 2011.
    '''
    def __init__(self, K=5, L=1, c=0.1, exp_w=None):
        '''
        :param K: maximum window size
        :param L: kept for backwards compatibility; CORN-U has one expert per window
        :param c: correlation threshold
        '''
        super(CORNU, self).__init__()
        self.K = K
        self.c = c
        self.exp_ret = np.ones(K)
        self.exp_w = exp_w

    def decide_by_history(self, X, last_b):
        self.record_history(X)
        n, m = self.history.shape

        if self.exp_w is None:
            self.exp_w = np.ones((self.K, m)) / m
        else:
            # expert k is credited with its own realised return (the original
            # code multiplied exp_ret row k by the return of expert k-1, and used
            # the weights after they had been refitted on that period)
            self.exp_ret *= self.exp_w.dot(self.history[-1, :])

        for k in range(self.K):
            self.exp_w[k, :] = corn_expert(self.history, k + 1, self.c)

        return self.exp_ret.dot(self.exp_w) / self.exp_ret.sum()
