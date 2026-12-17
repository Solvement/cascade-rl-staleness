"""Private data paths, exact input fingerprints and validated archive downloads."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

DEFAULT = Path.home() / "acquired-routing-work"
DATA = Path(os.environ.get("ROUTING_DATA", DEFAULT / "data"))
EXPECTED = json.loads(Path(__file__).with_name("expected.json").read_bytes())


def panel(name):
    blob = (DATA / (name + ".json")).read_bytes()
    if hashlib.sha256(blob).hexdigest() != EXPECTED["panels"][name]:
        raise ValueError(f"{name}.json does not match the published split")
    return json.loads(blob)


@lru_cache(maxsize=1)
def read_archive(url, total):
    """Load a user-provided archive or fetch its official, checksum-pinned source."""
    import requests

    (source,) = [s for s in EXPECTED["archives"] if s["url"] == url]
    filename = url.split("/")[-1]
    if "ROUTING_ARCHIVES" in os.environ:
        blob = (Path(os.environ["ROUTING_ARCHIVES"]) / filename).read_bytes()
    else:
        print("Fetching", filename, flush=True)
        # Some mirrors only allow short range requests. Accept a full response
        # if the origin ignores the first Range header.
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        chunks = []
        with requests.Session() as session:
            session.mount(
                "https://",
                HTTPAdapter(
                    max_retries=Retry(
                        total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
                    )
                ),
            )
            step = 4 * 1024**2
            for start in range(0, total, step):
                stop = min(start + step, total) - 1
                r = session.get(url, headers={"Range": f"bytes={start}-{stop}"}, timeout=(15, 120))
                r.raise_for_status()
                if r.status_code == 200 and start == 0:
                    chunks.append(r.content)
                    break
                if (
                    r.status_code != 206
                    or len(r.content) != stop - start + 1
                    or r.headers.get("Content-Range") != f"bytes {start}-{stop}/{total}"
                ):
                    raise ValueError(
                        f"Invalid range for {filename}. Use --archives for local files."
                    )
                chunks.append(r.content)
        blob = b"".join(chunks)
    if not (
        total == len(blob) == source["bytes"]
        and hashlib.sha256(blob).hexdigest() == source["sha256"]
    ):
        raise ValueError(f"{filename} differs from the official snapshot used in the study")
    return blob
