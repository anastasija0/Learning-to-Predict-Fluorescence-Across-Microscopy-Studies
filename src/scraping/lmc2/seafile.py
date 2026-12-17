import posixpath
import sys
from collections import Counter
from pathlib import PurePosixPath
from urllib.parse import quote, urlparse

import requests

SHARE_LINK = "https://seafile.lirmm.fr/d/6b9534811c8e4ed989a9/"


def parse_link(link):
    url = urlparse(link)
    parts = url.path.strip("/").split("/")
    if len(parts) < 2 or parts[0] != "d":
        raise ValueError(f"not a Seafile folder link (.../d/<token>/): {link}")
    return f"{url.scheme}://{url.netloc}", parts[1]


def list_folder(server, token, path="/"):
    response = requests.get(f"{server}/api/v2.1/share-links/{token}/dirents/",
                            params={"path": path}, timeout=60)
    if response.status_code in (403, 404):
        raise SystemExit(f"HTTP {response.status_code} for {path!r}: the link may have expired, be "
                         "password-protected, or not allow downloads. Open it in a browser to check.")
    response.raise_for_status()
    folders, files = [], []
    for entry in response.json()["dirent_list"]:
        if entry["is_dir"]:
            folders.append(entry.get("folder_path") or posixpath.join(path, entry["folder_name"], ""))
        else:
            files.append((entry.get("file_path") or posixpath.join(path, entry["file_name"]), entry.get("size", 0)))
    return folders, files


def walk(server, token, path="/"):
    folders, files = list_folder(server, token, path)
    yield from files
    for folder in folders:
        print("  listing", folder, file=sys.stderr)
        yield from walk(server, token, folder)


def file_url(server, token, path):
    return f"{server}/d/{token}/files/?dl=1&p={quote(path)}"


if __name__ == "__main__":
    server, token = parse_link(sys.argv[1] if len(sys.argv) > 1 else SHARE_LINK)
    folders, files = list_folder(server, token)
    print(f"top level: {len(folders)} folders {folders[:10]}\n           {len(files)} files {[p for p, _ in files[:10]]}\n")

    everything = list(walk(server, token))
    total = sum(size for _, size in everything)
    print(f"\n{len(everything)} files, {total / 1e9:.1f} GB in total")

    per_folder = Counter(PurePosixPath(p).parts[1] if len(PurePosixPath(p).parts) > 2 else "(top level)"
                         for p, _ in everything)
    print("\nfiles per top-level folder:")