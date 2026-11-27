from ..tdagent import TDAgent
import numpy as np

class SP(TDAgent):
    '''Switching Portfolio (Singer, 1997), fixed switching rate gamma.

    The weights are first moved by the last price relative (wealth-proportional
    update) and then mixed with the uniform portfolio.
    '''
    def __init__(self, gamma=0.25, last_b=None):
        super(SP, self).__init__()
        self.gamma = gamma
        self.last_b = last_b

    def decide_by_history(self, x, last_b):
        self.record_history(x)
        nx = self.history[-1,:].ravel()
        if self.last_b is None:
            self.last_b = np.ones(nx.size) / nx.size
        # weights after the last price move
        drifted = self.last_b * nx / np.dot(self.last_b, nx)
        b = drifted * (1-self.gamma-self.gamma/nx.size) + self.gamma/nx.size
        b = b / np.sum(b)
        self.last_b = b
        return b
