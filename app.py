"""Start the web app.

Run:  python app.py   then open http://127.0.0.1:7860

A hosting service sets HOST and PORT itself.
"""

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from webapp.classifiers import load_classifiers
from webapp.page import LAUNCH_OPTIONS, build_page


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    page = build_page(load_classifiers())
    page.launch(
        server_name=os.environ.get("HOST", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", "7860")),
        **LAUNCH_OPTIONS,
    )


if __name__ == "__main__":
    main()
