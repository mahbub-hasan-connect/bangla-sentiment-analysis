"""Pack what the BanglaBERT notebook needs into one file to upload to Kaggle.

Run:  python src/make_kaggle_zip.py   (after prepare_data.py)
Writes data/bangla-sentiment-kaggle.zip. The test set is left out on purpose,
so the notebook cannot use it by accident. Keep the Kaggle dataset private,
because the SentNoB data card states no licence.
"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from load_data import DATA_DIR
from prepare_data import CLEAN_DIR

SRC = Path(__file__).resolve().parent
FILES = [
    CLEAN_DIR / "train.csv",
    CLEAN_DIR / "val.csv",
    SRC / "score.py",
    SRC / "confusion.py",
    SRC / "load_data.py",
]
ZIP_FILE = DATA_DIR / "bangla-sentiment-kaggle.zip"


def main():
    with ZipFile(ZIP_FILE, "w", ZIP_DEFLATED) as bundle:
        for path in FILES:
            bundle.write(path, path.name)
    print(f"Wrote {ZIP_FILE} with {', '.join(path.name for path in FILES)}")


if __name__ == "__main__":
    main()
