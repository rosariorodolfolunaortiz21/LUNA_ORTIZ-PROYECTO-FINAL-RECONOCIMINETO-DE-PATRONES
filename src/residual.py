import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .comun import ids_train, leer_pozo
from .prediccion import predecir_base


def feats(h, pred, sel, i0, ntail):
    md, z, x, y = h.MD.values, h.Z.values, h.X.values, h.Y.values
    tv = h.TVT_input.values
    j = max(0, i0 - 300)
    den = md[i0] - md[j] + 1e-6
    s_tvt = (tv[i0] - tv[j]) / den
    s_z = (z[i0] - z[j]) / den
    az = np.arctan2(y[sel] - y[i0], x[sel] - x[i0])
    dmd = md[sel] - md[i0]
    dz = z[i0] - z[sel]
    n = len(sel)
    return np.c_[dmd, dz, pred[sel] - tv[i0], np.full(n, s_tvt), np.full(n, s_z),
                 np.sin(az), np.cos(az), np.full(n, ntail), np.full(n, i0), dz / (dmd + 1)]


def nuevo_modelo():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                         min_samples_leaf=200, l2_regularization=1.0,
                                         random_state=0)


def construir_dataset(vec, root, cada=10):
    """Una fila por cada 'cada' puntos de la cola; objetivo = TVT real - prediccion base."""
    Xs, ys, gs = [], [], []
    for k, wid in enumerate(ids_train(root)):
        h = leer_pozo(wid, "train", root)
        pred, tailm = predecir_base(h, wid, vec)
        tail = np.where(tailm)[0]
        if len(tail) == 0 or (~tailm).sum() == 0:
            continue
        i0 = np.where(~tailm)[0].max()
        sel = tail[::cada]
        Xs.append(feats(h, pred, sel, i0, len(tail)))
        ys.append(h.TVT.values[sel] - pred[sel])
        gs.append(np.full(len(sel), k))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)


def entrenar(X, y):
    m = nuevo_modelo()
    m.fit(X, y)
    return m
