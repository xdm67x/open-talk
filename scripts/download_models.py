"""Download the pinned model files: `uv run scripts/download_models.py`.

The only code in the project that touches the network, and only to fetch model files (never audio).
Files go to $OPEN_TALK_MODEL_DIR or else ~/.cache/open-talk/ (the same default as src/open_talk_mcp/speaker.py).
No model groups: the production default is already small (306 MB to download, 377 MB on disk: speaker 23 MB,
Canary STT 154 MB, Supertonic TTS 129 MB), so CI tests the very models users run and downloads all of them.
A .tar.bz2 is checked against its pinned sha256 BEFORE it is read, extracted member by member (regular files and
directories under the one pinned top-level directory, nothing else), then renamed into place. Stdlib only.
Files or directories already there and verified are kept.
"""

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

MODEL_DIR_ENV = "OPEN_TALK_MODEL_DIR"
ARCHIVE_MARK = ".archive-sha256"  # written into an extracted directory: which pinned archive it came from
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
# (name, url, sha256): a file, or for a .tar.bz2 the directory it extracts to. Each sha256 was computed over the real
# download and equals the digest GitHub shows for that release asset. The release tags are mutable: a replaced asset
# fails the check loudly instead of being used. Adding a model is one more line here.
MODELS = [
    (
        "nemo_en_speakerverification_speakernet.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_speakerverification_speakernet.onnx",
        "d204dc8aac0014b8543f05fc8e310510c7022bc65b6452c203ec205ef7a66b23",
    ),
    (  # STT: NeMo Canary-180M-Flash int8 (en, es, de, fr), CC-BY-4.0
        "sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8",
        f"{RELEASES}/asr-models/sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8.tar.bz2",
        "7a38ed8b13f014ad632b09ff8d22e0c6f1359dd046af9235d281dfae841b9ab9",
    ),
    (  # TTS: Supertonic 3 int8 (31 languages, 10 voices), code MIT, weights OpenRAIL-M
        "sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
        f"{RELEASES}/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2",
        "82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427",
    ),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, url: str, sha256: str, tmp: Path) -> int:
    """Download `url` to `tmp`, which is only kept if the hash matches. Returns the size in bytes."""
    digest = hashlib.sha256()
    try:
        with tmp.open("wb") as out, urllib.request.urlopen(url, timeout=60) as response:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
    except OSError as exc:  # includes URLError, HTTPError and timeouts
        sys.exit(f"error: cannot fetch {name} from {url}: {exc}")
    if digest.hexdigest() != sha256:
        sys.exit(f"error: {name}: sha256 mismatch (expected {sha256}, got {digest.hexdigest()}); partial file removed")
    return tmp.stat().st_size


def extract(archive: Path, name: str, into: Path) -> None:
    """Untrusted archive: refuse anything but plain files and directories inside `name`/ (no absolute path, no `..`, no link)."""
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or path.parts[:1] != (name,) or not (member.isfile() or member.isdir()):
                sys.exit(f"error: {name}: unsafe or unexpected archive member {member.name!r}; nothing installed")
            target = into.joinpath(*path.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("wb") as out:  # content only: no mode bits, no owner
                shutil.copyfileobj(source, out)


def install(name: str, url: str, sha256: str, directory: Path) -> None:
    final = directory / name
    is_archive = url.endswith(".tar.bz2")
    mark = final / ARCHIVE_MARK
    present = mark.is_file() and mark.read_text() == sha256 if is_archive else final.is_file() and sha256_of(final) == sha256
    if present:
        print(f"{name}: already present, sha256 verified, skipped")
        return
    print(f"{name}: downloading from {url}")
    work = Path(tempfile.mkdtemp(dir=directory, prefix=f"{name}.", suffix=".part"))  # same filesystem: the rename is atomic
    try:
        size = fetch(name, url, sha256, work / "download")
        if is_archive:
            extract(work / "download", name, work)
            (work / name / ARCHIVE_MARK).write_text(sha256)
            shutil.rmtree(final, ignore_errors=True)  # a stale version of the directory, never a half-written one
        os.replace(work / ("download" if not is_archive else name), final)
        print(f"{name}: downloaded {size / 1e6:.1f} MB, sha256 verified, saved to {final}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    directory = Path(os.environ.get(MODEL_DIR_ENV) or Path.home() / ".cache" / "open-talk")
    directory.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        install(*model, directory)


if __name__ == "__main__":
    main()
