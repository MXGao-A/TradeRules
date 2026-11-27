from ..tdagent import TDAgent
from .anticor1 import anticor_update
import numpy as np


class ANTICOR2(TDAgent):
    '''Anticor(Anticor): a second Anticor layer run on the daily relatives of
    the first-layer Anticor_w experts (w = 2..window). Called
    "ANTICOR(ANTICOR)" in Borodin et al. (2004) and in the OLPS toolbox.
    '''
    def __init__(self, window=30, exp_w=None):
        super(ANTICOR2, self).__init__()
        if window < 3:
            raise ValueError('window must be >= 3')
        self.window = window
        n_exp = window - 1
        self.exp_w = exp_w                               # layer 1: (experts, assets)
        self.exp_w2 = np.ones((n_exp, n_exp)) / n_exp    # layer 2: (experts, layer-1 experts)
        self.exp_ret2 = np.ones(n_exp)                   # wealth of the layer-2 experts
        self.data_day = None                             # realised relatives of layer-1 experts

    def decide_by_history(self, x, last_b):
        self.record_history(x)
        n, m = self.history.shape
        x_last = self.history[-1, :]

        if self.exp_w is None:
            self.exp_w = np.ones((self.window - 1, m)) / m
        else:
            # realised relatives of the portfolios the experts held over the
            # latest period (computed before they are updated on that period)
            r1 = self.exp_w.dot(x_last)
            r2 = self.exp_w2.dot(r1)
            self.exp_ret2 *= r2
            self.exp_ret2 /= self.exp_ret2.sum()
            self.data_day = r1[None, :] if self.data_day is None else np.vstack((self.data_day, r1))
            # let the holdings drift with prices
            self.exp_w = self.exp_w * x_last / r1[:, None]
            self.exp_w2 = self.exp_w2 * r1 / r2[:, None]

        for k in range(1, self.window):
            self.exp_w[k - 1, :] = anticor_update(self.history, self.exp_w[k - 1, :], k + 1)
            if self.data_day is not None:
                self.exp_w2[k - 1, :] = anticor_update(self.data_day, self.exp_w2[k - 1, :], k + 1)

        weight1 = self.exp_ret2.dot(self.exp_w2) / self.exp_ret2.sum()
        return self.exp_w.T.dot(weight1)
