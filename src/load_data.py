"""Download the SentNoB dataset once, then read it from the data folder."""

import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd

BASE_URL = "https://huggingface.co/datasets/sustcsenlp/bn_sentiment_noisy_dataset/resolve/main/"
FILES = {"train": "Train.csv", "val": "Val.csv", "test": "Test.csv"}
LABEL_NAMES = {0: "neutral", 1: "positive", 2: "negative"}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download(url):
    """Return the file, waiting and trying again if the site says "too many requests"."""
    for wait in (5, 15, 30, None):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except HTTPError as error:
            if error.code != 429 or wait is None:
                raise
            print(f"The site is busy, trying again in {wait} seconds...")
            time.sleep(wait)


def load_split(name):
    """Return one split ("train", "val" or "test") with columns text and label."""
    path = DATA_DIR / FILES[name]
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        path.write_bytes(download(BASE_URL + FILES[name]))

    df = pd.read_csv(path, encoding="utf-8")
    df = df.rename(columns={"Data": "text", "Label": "label"})
    return df[["text", "label"]]


if __name__ == "__main__":
    for split in FILES:
        print(f"{split}: {len(load_split(split)):,} comments")
