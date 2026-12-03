import glob, os
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from .comun import STEP


class Vecinos:
    """Nube de puntos (X, Y, ANCC) de train para estimar la estructura con pozos cercanos."""

    def __init__(self, root, step=STEP):
        P, A, ids = [], [], []
        for f in sorted(glob.glob(root + "/train/*__horizontal_well.csv")):
            wid = os.path.basename(f).split("__")[0]
            s = pd.read_csv(f, usecols=["X", "Y", "ANCC"]).iloc[::step].dropna()
            P.append(s[["X", "Y"]].values)
            A.append(s.ANCC.values)
            ids.extend([wid] * len(s))
        self.P, self.A, self.ids = np.vstack(P), np.concatenate(A), np.array(ids)
        self.tree = cKDTree(self.P)

    def ancc_hat(self, xy, wid, K=12, kq=300):
        """Promedio ponderado por distancia (IDW) de los K vecinos de OTROS pozos."""
        d, ix = self.tree.query(xy, k=kq)
        out = np.full(len(xy), np.nan)
        for r in range(len(xy)):
            v = self.ids[ix[r]] != wid  # excluye el propio pozo (sin fuga)
            if v.sum() < 4:
                continue
            dd, ii = d[r][v][:K], ix[r][v][:K]
            w = 1.0 / (dd ** 2 + 100.0)
            out[r] = (self.A[ii] * w).sum() / w.sum()
        return out
