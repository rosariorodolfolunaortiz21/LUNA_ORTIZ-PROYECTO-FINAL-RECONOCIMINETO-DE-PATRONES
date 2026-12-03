import numpy as np
from .comun import A_DZ, B_DELTA


def predecir_base(h, wid, vec, a=A_DZ, b=B_DELTA):
    """TVT = ultimo_TVT + a*(Z_ultimo - Z) + b*(cambio de ANCC estimado con vecinos)."""
    known = h["TVT_input"].notna().values
    if not known.any():
        return np.zeros(len(h)), ~known
    i0 = np.where(known)[0].max()
    tail = np.where(~known)[0]
    base = h["TVT_input"].values[i0]
    pred = np.full(len(h), base)
    if len(tail):
        md, z = h.MD.values, h.Z.values
        q = np.r_[i0, tail[::20], tail[-1]]
        Ah = vec.ancc_hat(h[["X", "Y"]].values[q], wid)
        if np.isnan(Ah).any():
            delta = np.zeros(len(tail))
        else:
            delta = np.interp(md[tail], md[q[1:]], Ah[1:] - Ah[0])
        pred[tail] = base + a * (z[i0] - z[tail]) + b * delta
    return pred, ~known
