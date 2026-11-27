from ..tdagent import TDAgent
import numpy as np


class M0(TDAgent):
    """ M0 (Borodin, El-Yaniv and Gogan, 2000): a Krichevsky-Trofimov style
    predictor. ``C[i]`` counts the periods in which asset ``i`` had the highest
    price relative; the weights are ``(C + beta) / (m * beta + sum(C))``.

    Reference:
        A. Borodin, R. El-Yaniv, V. Gogan. On the competitive theory and
        practice of portfolio selection, LATIN 2000.
    """

    def __init__(self, beta=0.5, C=None):
        """
        :param beta: prior count added to every asset.
        """
        super(M0, self).__init__()
        self.beta = beta
        self.C = C

    def decide_by_history(self, x, last_b):
        x = self.get_last_rpv(x)
        m = x.size
        if self.C is None:
            self.C = np.zeros((m,1))
        # count the latest period first, then predict: the weights for the next
        # period use every relative seen so far (the original order left the
        # most recent one out, i.e. traded on one-period-stale counts)
        self.C[np.argmax(x)] += 1
        b = (self.C + self.beta) / (m * self.beta + np.ones((1,m)).dot(self.C))

        return b.ravel()

