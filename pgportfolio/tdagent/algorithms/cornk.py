from ..tdagent import TDAgent
from .cornu import corn_expert
import numpy as np


class CORNK(TDAgent):
    '''CORN-K: experts for every window w = 1..K and threshold rho = l / L
    (l = 0..L-1); only the top ``pc`` fraction of experts by wealth are
    combined, weighted by their wealth.

    Reference:
        B. Li, S. C. H. Hoi, V. Gopalkrishnan. CORN: Correlation-driven
        nonparametric learning approach for portfolio selection, ACM TIST 2011.
    '''
    def __init__(self, K=5, L=10, pc=0.1, exp_w=None):
        '''
        :param K: maximum window size
        :param L: number of correlation thresholds
        :param pc: fraction of experts combined
        '''
        super(CORNK, self).__init__()
        self.K = K
        self.L = L
        self.pc = pc
        self.n_exp = K * L
        self.exp_ret = np.ones(self.n_exp)
        self.exp_w = exp_w

    def decide_by_history(self, X, last_b):
        self.record_history(X)
        n, m = self.history.shape

        if self.exp_w is None:
            self.exp_w = np.ones((self.n_exp, m)) / m
        else:
            self.exp_ret *= self.exp_w.dot(self.history[-1, :])

        for k in range(self.K):
            for l in range(self.L):
                self.exp_w[k * self.L + l, :] = corn_expert(self.history, k + 1, l / self.L)

        # the nc experts with the highest wealth (the original took index
        # n_exp - nc + 1 of the ascending sort: one expert too few, and an
        # IndexError when nc == 1)
        nc = max(1, int(np.ceil(self.pc * self.n_exp)))
        threshold = np.sort(self.exp_ret)[self.n_exp - nc]
        top = (self.exp_ret >= threshold).astype(float)
        return (top * self.exp_ret).dot(self.exp_w) / np.sum(top * self.exp_ret)
