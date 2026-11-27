from __future__ import absolute_import
import numpy as np
from scipy.spatial.distance import cdist, euclidean

class TDAgent(object):
    '''Traditional Agent.
    parent class for algorithms(new-style)
    '''

    def __init__(self, history=None, cum_ret=None, last_b=None):
        '''init
        :param X: input
        :param history: a history list of relative price vector
        '''
        self.history = history
        self.cum_ret = cum_ret
        self.last_b = last_b

    def decide_by_history(self, x, last_b):
        '''calculate new portfolio weight vector.
        :param x: input x
        :last_b: last portfolio weight vector
        '''
        raise NotImplementedError('subclass must implement this!')

    def get_last_rpv(self, x):
        '''remove dimension of input. Return last relative price vector.
        :param x: matrix with shape (1, window_size, coin_number+1)
        '''
        if x.ndim == 3:
            #print x.shape
            last_rpv = x[0,:,-1] # output a vector with shape (x.size,)
        else:
            last_rpv = x #if it has already been processed just return x
        return last_rpv

    def record_history(self, x):
        """Append the latest price relative to ``self.history`` (periods x assets).

        The rows live in a buffer that grows geometrically, so recording T
        periods costs O(T) instead of the O(T^2) of repeated ``np.vstack``.
        """
        nx = np.asarray(self.get_last_rpv(x), dtype=float).ravel()
        buf = getattr(self, '_history_buf', None)
        n = 0 if self.history is None else self.history.shape[0]
        if buf is None or buf.shape[1] != nx.size or n >= buf.shape[0] or \
                (self.history is not None and not np.shares_memory(buf, self.history)):
            new_buf = np.empty((max(256, 2 * n + 1), nx.size))
            if n:
                new_buf[:n] = self.history
            buf = self._history_buf = new_buf
        buf[n] = nx
        self.history = buf[:n + 1]

    def get_close(self):
        '''Price paths implied by the recorded relatives (first row = 1).'''
        close = np.ones(self.history.shape)
        close[1:] = np.cumprod(self.history[1:], axis=0)
        return close

    def simplex_proj(self, y):
        '''projection of y onto simplex. '''
        m = len(y)
        bget = False

        s = sorted(y, reverse = True)
        tmpsum = 0.

        for ii in range(m-1):
            tmpsum = tmpsum + s[ii]
            tmax = (tmpsum - 1) / (ii + 1)
            if tmax >= s[ii+1]:
                bget = True
                break

        if not bget:
            tmax = (tmpsum + s[m-1] - 1) / m

        return np.maximum(0, y-tmax)

    def euclidean_proj_simplex(self, v, s=1):
        '''Compute the Euclidean projection on a positive simplex
        :param v: n-dimensional vector to project
        :param s: int, radius of the simple

        return w numpy array, Euclidean projection of v on the simplex

        Original author: John Duchi
        '''
        assert s>0, "Radius s must be positive (%d <= 0)" % s

        n, = v.shape # raise ValueError if v is not 1D
        # check if already on the simplex
        if v.sum() == s and np.all(v >= 0):
            return v

        # get the array of cumulaive sums of a sorted copy of v
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u)
        # get the number of >0 components of the optimal solution
        rho = np.nonzero(u * np.arange(1, n+1) > (cssv - s))[0][-1]
        # compute the Lagrange multiplier associated to the simplex constraint
        theta = (cssv[rho] - s) / (rho + 1.)
        w = (v-theta).clip(min=0)
        return w

    def l1_median_VaZh(self, X, eps=1e-5):
        '''calculate the L1_median of X with the l1median_VaZh method
        '''
        y = np.mean(X, 0)

        while True:
            D = cdist(X, [y])
            nonzeros = (D != 0)[:, 0]

            Dinv = 1 / D[nonzeros]
            Dinvs = np.sum(Dinv)
            W = Dinv / Dinvs
            T = np.sum(W * X[nonzeros], 0)
            num_zeros = len(X) - np.sum(nonzeros)
            if num_zeros == 0:
                y1 = T
            elif num_zeros == len(X):
                return y
            else:
                R = (T - y) * Dinvs
                r = np.linalg.norm(R)
                rinv = 0 if r==0 else num_zeros/r
                y1 = max(0, 1-rinv)*T + min(1, rinv)*y

            if euclidean(y, y1) < eps:
                return y1

            y = y1
