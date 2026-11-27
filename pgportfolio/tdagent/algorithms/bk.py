from ..tdagent import TDAgent
from .pattern import past_windows, log_optimal_weights
import numpy as np


class BK(TDAgent):
    '''Nonparametric kernel-based log-optimal strategy (B^K).

    Expert (k, l), k = 1..K, l = 1..L, uses the periods that followed every
    past window of length k within Frobenius distance c / l of the latest
    window. One extra expert uses the whole history. Experts are combined by
    their wealth with a uniform prior.

    Reference:
        L. Gyorfi, G. Lugosi, F. Udina. Nonparametric kernel-based sequential
        investment strategies, Mathematical Finance 16 (2006).
    '''
    def __init__(self, K=5, L=10, c=1, exp_w=None):
        super(BK, self).__init__()
        self.K = K
        self.L = L
        self.c = c
        self.n_exp = K * L + 1               # row K*L is the whole-history expert
        self.exp_ret = np.ones(self.n_exp)
        self.exp_w = exp_w

    def decide_by_history(self, x, last_b):
        self.record_history(x)
        data = self.history
        n, m = data.shape

        if self.exp_w is None:
            self.exp_w = np.ones((self.n_exp, m)) / m
        else:
            # realised return of the weights each expert held over the latest
            # period, booked before the experts are refitted on that period
            self.exp_ret *= self.exp_w.dot(data[-1, :])

        self.exp_w[self.K * self.L, :] = log_optimal_weights(data)
        for k in range(1, self.K + 1):
            for l in range(1, self.L + 1):
                # (the original indexed rows with (k-1)*L+l for k from 0, so
                # experts overwrote each other and the whole-history expert)
                self.exp_w[(k - 1) * self.L + (l - 1), :] = self.update(data, k, l, self.c)

        return self.exp_ret.dot(self.exp_w) / self.exp_ret.sum()

    def update(self, data, k, l, c):
        '''Weights of expert (k, l): window length k >= 1, radius c / l (l >= 1).'''
        T, N = data.shape
        if T <= k + 1:
            return np.ones(N) / N
        windows, following, latest = past_windows(data, k)
        dist = np.sqrt(np.sum((windows - latest) ** 2, axis=1))
        matched = following[dist <= c / l]
        if len(matched) == 0:
            return np.ones(N) / N
        return log_optimal_weights(matched)
