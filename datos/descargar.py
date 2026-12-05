import pathlib, zipfile
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "rogii-wellbore-geology-prediction"
OUT = pathlib.Path("datos/raw")
OUT.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()
api.competition_download_files(COMP, path=str(OUT), quiet=False)
for z in OUT.glob("*.zip"):
    zipfile.ZipFile(z).extractall(OUT)
    z.unlink()
print("listo")
