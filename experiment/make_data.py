from pathlib import Path
import numpy as np
rng=np.random.default_rng(1701)
def save(**arrays):
    np.savez_compressed('data.npz',**{k:a.astype('float32') if a.dtype.kind=='f' else a for k,a in arrays.items()})
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
X,y=load_digits(return_X_y=True)
idx=train_test_split(np.arange(len(y)),train_size=600,random_state=17,stratify=y)[0]
X=X[idx].astype('uint8')
y=y[idx].astype('int16')
save(X=X,y=y)
