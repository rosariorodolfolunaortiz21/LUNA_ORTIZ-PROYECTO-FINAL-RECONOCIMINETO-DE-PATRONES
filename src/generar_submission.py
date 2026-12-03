import os
import glob
import numpy as np, pandas as pd
from .comun import ROOT, SHRINK
from .vecinos import Vecinos
from .prediccion import predecir_base
from .residual import construir_dataset, entrenar, feats


def predecir_test(vec, modelo):
    rows = []
    for f in sorted(glob.glob(ROOT + "/test/*__horizontal_well.csv")):
        wid = os.path.basename(f).split("__")[0]
        h = pd.read_csv(f)
        pred, tailm = predecir_base(h, wid, vec)
        tail = np.where(tailm)[0]
        if len(tail) and (~tailm).sum() > 0:
            i0 = np.where(~tailm)[0].max()
            pred[tail] = pred[tail] + SHRINK * modelo.predict(feats(h, pred, tail, i0, len(tail)))
        rows.append(pd.DataFrame({"id": [f"{wid}_{i}" for i in tail], "tvt": pred[tail]}))
    return pd.concat(rows, ignore_index=True)


def main(salida=os.environ.get("SALIDA", "salida")):
    vec = Vecinos(ROOT)
    X, y, _ = construir_dataset(vec, ROOT)
    modelo = entrenar(X, y)
    sub = predecir_test(vec, modelo)
    ss = pd.read_csv(ROOT + "/sample_submission.csv")
    sub = ss[["id"]].merge(sub, on="id", how="left")
    sub["tvt"] = sub["tvt"].fillna(0.0)
    os.makedirs(salida, exist_ok=True)
    sub.to_csv(f"{salida}/submission.csv", index=False)
    print(sub.shape, int(sub.tvt.isna().sum()))


if __name__ == "__main__":
    main()
