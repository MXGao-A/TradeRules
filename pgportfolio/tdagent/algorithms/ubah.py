from ..tdagent import TDAgent
import numpy as np

class UBAH(TDAgent):
    '''Uniform buy and hold: equal weights at the start, never rebalanced.'''
    buy_and_hold = True   # tells the backtest engine to keep the drifted book

    def __init__(self, b = None):
        super(UBAH, self).__init__()
        self.b = b

    def decide_by_history(self, x, last_b):
        '''return new portfolio vector
        :param x: input matrix
        :param last_b: last portfolio weight vector (not used: the holdings are
            drifted with the last price relative, so the result is the same
            whether the caller passes target or post-move weights)
        '''
        x = self.get_last_rpv(x)
        if self.b is None:
            self.b = np.ones(x.size) / x.size
        else:
            self.b = self.b * x / np.dot(self.b, x)
        return self.b
