"""Restore the real-image inputs used in the report from their upstream sources."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import file_digest
from http.client import HTTPException
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


DATA = Path(__file__).resolve().parent / "data"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/lgmoneda/br-coins/"
USER_AGENT = "CoinLocalizationCoursework/1.0 (https://github.com/kaikailuo/Coin-Localization)"


@dataclass(frozen=True)
class DatasetFile:
    path: Path
    url: str
    sha256: str


def dataset_files() -> list[DatasetFile]:
    groups = json.loads((DATA / "download_manifest.json").read_text(encoding="utf-8"))
    files = [
        DatasetFile(Path(folder) / relative, group["base_url"] + quote(relative), digest)
        for folder, group in groups.items()
        for relative, digest in group["sha256"].items()
    ]
    subset = json.loads((DATA / "generalization.json").read_text(encoding="utf-8"))
    for row in subset:
        path = Path(row["image"]).relative_to("real")
        if row["source"] == "brazilian-coins":
            label = path.parent / "labels" / Path(row["archive_label"]).name
            for dest, member, digest in (
                (path, row["archive_image"], row["image_sha256"]),
                (label, row["archive_label"], row["label_sha256"]),
            ):
                url = KAGGLE + quote(member, safe="") + "?datasetVersionNumber=2"
                files.append(DatasetFile(dest, url, digest))
        elif row["source"] == "wikimedia-commons":
            url = row["source_url"].replace("/wiki/File:", "/wiki/Special:FilePath/", 1)
            files.append(DatasetFile(path, url, row["image_sha256"]))
    return files


def sha256sum(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def already_present(path: Path, expected: str) -> bool:
    if not path.exists():
        return False
    if sha256sum(path) != expected:
        raise ValueError("existing file has a different SHA-256; move it aside and rerun")
    return True


def download(item: DatasetFile, directory: Path) -> bool:
    """Return true if a new file was downloaded and verified."""
    destination = directory / item.path
    if already_present(destination, item.sha256):
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(item.url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        temporary = None
        try:
            with urlopen(request, timeout=30) as response:
                with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as file:
                    temporary = Path(file.name)
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
            if sha256sum(temporary) != item.sha256:
                raise ValueError("downloaded file has a different SHA-256")
            if already_present(destination, item.sha256):
                return False
            temporary.replace(destination)
            return True
        except (OSError, HTTPException, ValueError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code in {401, 403, 404}):
                raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        sleep(2 ** attempt)
    raise AssertionError("download attempts exhausted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "real", help="destination (default: data/real)")
    args = parser.parse_args()
    files = dataset_files()
    print(f"Preparing {len(files)} images and annotation files in {args.output.resolve()}", flush=True)
    downloaded = skipped = failed = 0
    with ThreadPoolExecutor(max_workers=6) as executor:
        pending = {executor.submit(download, item, args.output): item for item in files}
        try:
            for count, future in enumerate(as_completed(pending), 1):
                try:
                    if future.result():
                        downloaded += 1
                    else:
                        skipped += 1
                except (OSError, HTTPException, ValueError) as error:
                    failed += 1
                    print(f"{pending[future].path}: {error}", file=sys.stderr, flush=True)
                if count % 20 == 0:
                    print(f"Checked {count}/{len(files)} files", flush=True)
        except KeyboardInterrupt:
            executor.shutdown(cancel_futures=True)
            return 130
    print(f"{downloaded} downloaded, {skipped} already verified, {failed} failed.")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
