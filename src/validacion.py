import numpy as np
from sklearn.model_selection import GroupKFold
from .comun import ids_train, leer_pozo
from .residual import nuevo_modelo


def rmse_baseline_constante(root):
    """Linea base: TVT constante igual al ultimo valor conocido, evaluada en la cola de cada pozo."""
    se, n = 0.0, 0
    for wid in ids_train(root):
        h = leer_pozo(wid, "train", root)
        known = h.TVT_input.notna().values
        if known.all() or not known.any():
            continue
        i0 = np.where(known)[0].max()
        e = h.TVT_input.values[i0] - h.TVT.values[~known]
        se += (e ** 2).sum()
        n += e.size
    return float(np.sqrt(se / n))


def cv_residual(X, y, g, shrinks=(0, 0.5, 0.75, 1.0)):
    """GroupKFold por pozo: ningun pozo ve sus propias etiquetas."""
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(X, y, g):
        m = nuevo_modelo()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    return {s: float(np.sqrt(((y - s * oof) ** 2).mean())) for s in shrinks}
