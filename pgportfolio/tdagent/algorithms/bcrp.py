from ..tdagent import TDAgent
from pgportfolio.tdagent.algorithms.crp import CRP
import numpy as np
from scipy.optimize import minimize

class BCRP(CRP):
    """ Best Constant Rebalanced Portfolio = Constant Rebalanced Portfolio constructed with hindsight. It is often used as benchmark.

    Reference:
        T. Cover. Universal Portfolios, 1991.
        http://www-isl.stanford.edu/~cover/papers/paper93.pdf
    """

    def __init__(self, last_b=None, data=None):
        """
        :param last_b: weight vector, if already known
        :param data: price relatives of the evaluation period, shape (periods, assets);
            used to optimise the weights when last_b is not given
        """
        super(BCRP, self).__init__()
        self.last_b = last_b
        if self.last_b is None and data is not None:
            self.last_b = self.get_weight(np.asarray(data))

    def get_weight(self, data):
        """ Find weights which maximize return on X in hindsight! """
        weights = opt_weights(data)
        return weights

    def decide_by_history(self, x, last_b):
        if self.last_b is None:
            raise ValueError('BCRP is a hindsight benchmark: pass the evaluation-period '
                             'price relatives as BCRP(data=...)')
        return self.last_b


def opt_weights(X, max_leverage=1):
    x_0 = max_leverage * np.ones(X.shape[1]) / float(X.shape[1])
    # maximise the mean log-return: same optimum as the terminal wealth
    # prod(X.dot(b)), but the objective stays O(1) for any number of periods
    objective = lambda b: -np.mean(np.log(np.maximum(X.dot(b), 1e-12))) * 1e4
    cons = ({'type': 'eq', 'fun': lambda b: max_leverage-np.sum(b)},)
    bnds = [(0., max_leverage)]*len(x_0)
    res = minimize(objective, x_0, bounds=bnds, constraints=cons, method='slsqp',
                   options={'ftol': 1e-10, 'maxiter': 1000})
    b = np.clip(res.x, 0., max_leverage)
    return b / b.sum() * max_leverage
