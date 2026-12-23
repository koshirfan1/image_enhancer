"""Generic asset downloader with progress and size validation."""
import urllib.request
from pathlib import Path

import config


def download(url, path, min_bytes=1_000_000, progress_cb=None):
    path = Path(path)
    if path.exists() and path.stat().st_size >= min_bytes:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress_cb and total:
                progress_cb(min(1.0, done / total))

    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Download adhura/kharab raha: {url}")
    tmp.replace(path)
    return path


def ensure_asset(name, progress_cb=None):
    """Download an asset from config.ASSETS, trying its mirrors if the main link fails."""
    a = config.ASSETS[name]
    errors = []
    for url in [a["url"], *a.get("mirrors", [])]:
        try:
            return download(url, a["path"], a["min_bytes"], progress_cb)
        except (OSError, RuntimeError) as e:  # HTTPError/URLError are OSError
            errors.append(f"{url} -> {e}")
    raise RuntimeError(f"'{name}' download nahi hua:\n" + "\n".join(errors))
