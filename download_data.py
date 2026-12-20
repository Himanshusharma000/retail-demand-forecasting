from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"data"/"raw"
def main():
    RAW.mkdir(parents=True,exist_ok=True)
    required=["sales_train_validation.csv","calendar.csv","sell_prices.csv"]
    if all((RAW/f).exists() for f in required):
        print("M5 source files already exist."); return
    subprocess.run(["kaggle","competitions","download","-c","m5-forecasting-accuracy","-p",str(RAW)],check=True)
    import zipfile
    zips=list(RAW.glob("*.zip"))
    if not zips: raise FileNotFoundError("Kaggle download completed but ZIP not found.")
    with zipfile.ZipFile(zips[0]) as zf: zf.extractall(RAW)
    missing=[f for f in required if not (RAW/f).exists()]
    if missing: raise FileNotFoundError(f"Missing M5 files after extraction: {missing}")
    print("M5 files downloaded and verified.")
if __name__=="__main__": main()
