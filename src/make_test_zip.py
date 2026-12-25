"""Pack what the prediction notebook needs into one file to upload to Kaggle.

Run:  python src/make_test_zip.py   (after prepare_data.py)
Writes data/bangla-sentiment-test.zip. The test comments go in without their
labels, so nothing on Kaggle can score the test set. Keep the Kaggle dataset
private, because the SentNoB data card states no licence.
"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from load_data import DATA_DIR
from train_simple import load_clean

SRC = Path(__file__).resolve().parent
ZIP_FILE = DATA_DIR / "bangla-sentiment-test.zip"


def pack(val, test, zip_file):
    """Write the validation set with labels, and only the text of the test set."""
    with ZipFile(zip_file, "w", ZIP_DEFLATED) as bundle:
        bundle.writestr("val.csv", val[["text", "label"]].to_csv(index=False))
        bundle.writestr("test_text.csv", test[["text"]].to_csv(index=False))
        for name in ("score.py", "load_data.py"):
            bundle.write(SRC / name, name)


if __name__ == "__main__":
    pack(load_clean("val"), load_clean("test"), ZIP_FILE)
    print(f"Wrote {ZIP_FILE} (no test labels inside)")
