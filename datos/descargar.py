import subprocess, zipfile, pathlib

COMP = "rogii-wellbore-geology-prediction"
OUT = pathlib.Path("datos/raw")
OUT.mkdir(parents=True, exist_ok=True)
subprocess.run(["kaggle", "competitions", "download", "-c", COMP, "-p", str(OUT)], check=True)
for z in OUT.glob("*.zip"):
    zipfile.ZipFile(z).extractall(OUT)
