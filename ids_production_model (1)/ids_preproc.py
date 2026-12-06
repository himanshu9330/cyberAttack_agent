import numpy as np
import pandas as pd

def select_cols(X, cols):
    if isinstance(X, pd.DataFrame):
        return X[list(cols)].to_numpy(dtype='float64')
    return np.asarray(X, dtype='float64')

def signed_log(a):
    return np.sign(a) * np.log1p(np.abs(a))

def clip_z(a, lo=-10, hi=10):
    return np.clip(a, lo, hi).astype('float32')
