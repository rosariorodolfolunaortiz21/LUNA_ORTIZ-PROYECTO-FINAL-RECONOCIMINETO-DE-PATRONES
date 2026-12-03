import os, glob
import pandas as pd

# Carpeta con train/, test/ y sample_submission.csv (se puede cambiar con la variable ROGII_ROOT)
ROOT = os.environ.get("ROGII_ROOT", "datos/raw")
A_DZ, B_DELTA, STEP, SHRINK = 0.3, 0.3, 25, 0.75


def ids_train(root=ROOT):
    fs = sorted(glob.glob(root + "/train/*__horizontal_well.csv"))
    return [os.path.basename(f).split("__")[0] for f in fs]


def leer_pozo(wid, split, root=ROOT):
    return pd.read_csv(f"{root}/{split}/{wid}__horizontal_well.csv")
