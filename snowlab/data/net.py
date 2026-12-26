"""Small, dependency-free HTTP helper: retries, atomic writes, on-disk cache."""
from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from pathlib import Path

_UA = {"User-Agent": "atmospheric-research-client/1.0"}


def get(url: str, byte_range: tuple[int, int] | None = None, timeout: float = 90, tries: int = 4) -> bytes:
    headers = dict(_UA)
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    err: Exception | None = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 401, 403, 404, 410):
                raise
            err = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            err = exc
        time.sleep(1.5 * 2 ** k)
    raise ConnectionError(f"could not download {url}: {err}")


def fetch(url: str, dest: Path, refresh: bool = False, timeout: float = 300) -> Path:
    """Download to ``dest`` unless already cached. The rename makes it atomic."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(get(url, timeout=timeout))
    os.replace(tmp, dest)
    return dest
