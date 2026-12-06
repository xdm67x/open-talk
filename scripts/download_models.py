"""Download the pinned model files: `uv run scripts/download_models.py`.

The only code in the project that touches the network, and only to fetch model files (never audio).
Files go to $OPEN_TALK_MODEL_DIR or else ~/.cache/open-talk/ (the same default as src/open_talk_mcp/speaker.py).
A file already there with the right sha256 is kept. Stdlib only.
"""

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

MODEL_DIR_ENV = "OPEN_TALK_MODEL_DIR"
# (file name, url, sha256). Adding a model is one more line here (ticket #9 does).
MODELS = [
    (
        "nemo_en_speakerverification_speakernet.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_speakerverification_speakernet.onnx",
        "d204dc8aac0014b8543f05fc8e310510c7022bc65b6452c203ec205ef7a66b23",
    ),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, url: str, sha256: str, directory: Path) -> None:
    """Download `url` next to its destination, check the hash, then rename it into place atomically."""
    fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=f"{name}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as response:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            sys.exit(f"error: {name}: sha256 mismatch (expected {sha256}, got {digest.hexdigest()}); partial file removed")
        os.replace(tmp, directory / name)  # atomic: a reader never sees a half-written model
    except OSError as exc:  # includes URLError, HTTPError and timeouts
        sys.exit(f"error: cannot fetch {name} from {url}: {exc}")
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    directory = Path(os.environ.get(MODEL_DIR_ENV) or Path.home() / ".cache" / "open-talk")
    directory.mkdir(parents=True, exist_ok=True)
    for name, url, sha256 in MODELS:
        if (directory / name).is_file() and sha256_of(directory / name) == sha256:
            print(f"{name}: already present, sha256 verified, skipped")
            continue
        print(f"{name}: downloading from {url}")
        fetch(name, url, sha256, directory)
        print(f"{name}: downloaded, sha256 verified, saved to {directory / name}")


if __name__ == "__main__":
    main()
