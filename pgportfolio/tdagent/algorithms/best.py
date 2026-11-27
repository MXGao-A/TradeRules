from ..tdagent import TDAgent
import numpy as np

class BEST(TDAgent):
    '''Best Stock Strategy: hold the single asset with the highest cumulative
    return over the whole period. A hindsight benchmark, not a tradable rule.
    '''
    def __init__(self, last_b=None, data=None):
        '''
        :param last_b: one-hot weight vector, if already known
        :param data: price relatives of the evaluation period, shape (periods, assets);
            used to find the best asset when last_b is not given
        '''
        super(BEST, self).__init__()
        self.last_b = last_b
        if self.last_b is None and data is not None:
            self.last_b = self.get_weight(np.asarray(data))

    @staticmethod
    def get_weight(data):
        n, m = data.shape
        tmp_cumprod_ret = np.cumprod(data, axis=0)
        best_ind = np.argmax(tmp_cumprod_ret[-1,:])
        b = np.zeros(m)
        b[best_ind] = 1
        return b

    def decide_by_history(self, data, last_b=None):
        if self.last_b is None:
            raise ValueError('BEST is a hindsight benchmark: pass the evaluation-period '
                             'price relatives as BEST(data=...)')
        return self.last_b.ravel()
