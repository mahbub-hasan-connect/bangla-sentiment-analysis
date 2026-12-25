"""Start the web app.

Run:  python app.py   then open http://127.0.0.1:7860

A hosting service such as Render sets PORT. The app then accepts visitors from outside.
HOST overrides the address in both cases.
"""

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
# Hugging Face's faster transfer can hang without an error, and then the port never opens.
# Plain downloads time out instead. This must be set before huggingface_hub is imported.
os.environ["HF_HUB_DISABLE_XET"] = "1"

from webapp.classifiers import load_classifiers
from webapp.page import LAUNCH_OPTIONS, build_page


def server_address() -> tuple[str, int]:
    """Return the address to listen on: public on a hosting service, private on a PC."""
    port = os.environ.get("PORT")
    default_host = "0.0.0.0" if port else "127.0.0.1"
    return os.environ.get("HOST") or default_host, int(port or 7860)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    page = build_page(load_classifiers())
    host, port = server_address()
    page.launch(
        server_name=host,
        server_port=port,
        **LAUNCH_OPTIONS,
    )


if __name__ == "__main__":
    main()
