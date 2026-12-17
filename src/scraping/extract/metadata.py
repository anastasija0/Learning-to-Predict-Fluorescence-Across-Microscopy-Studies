import hashlib
import json
import sys
import time
from pathlib import Path

import tifffile

from scraping.extract.ome import parse_ome
from scraping.extract.stats import pixel_stats

TEXT_FILES = {".json", ".tsv", ".csv", ".txt", ".xml", ".md"}
MAX_TEXT_BYTES = 20 * 1024 * 1024


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_image(path):
    with tifffile.TiffFile(path, is_ome=False) as tif:
        xml = tif.pages[0].description or ""
        series = tif.series[0]
        pixels = series.asarray()
        fields = {"axes": series.axes, "shape": json.dumps(list(series.shape)), "dtype": str(pixels.dtype)}
    annotations = []
    if "<OME" in xml:
        ome, annotations = parse_ome(xml)
        fields.update(ome)
        fields["ome_xml"] = xml
    fields.update(pixel_stats(pixels))
    return fields, annotations


def read(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        fields, annotations = read_image(path)
        fields["extracted_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return {"fields": fields, "annotations": annotations}
    if suffix in TEXT_FILES and path.stat().st_size <= MAX_TEXT_BYTES:
        return {"text": path.read_text(errors="replace")}
    return {}


def measure(path, checksum=None):
    # everything recorded about a file: (size, sha256, read()). The CPU-heavy part, so it runs in worker processes.
    # checksum: its SHA-256 if already known (computed while unzipping it), so the file is read only once here
    path = Path(path)
    return path.stat().st_size, checksum or sha256(path), read(path)


def write(con, file_id, info):
    if "fields" in info:
        columns = {row[1] for row in con.execute("PRAGMA table_info(file_meta)")}
        fields = {k: v for k, v in info["fields"].items() if k in columns}     # tolerate schema differences
        con.execute(f"INSERT OR REPLACE INTO file_meta (file_id, {', '.join(fields)}) "
                    f"VALUES (?{', ?' * len(fields)})", [file_id, *fields.values()])
        con.execute("DELETE FROM file_annotations WHERE file_id = ?", (file_id,))
        con.executemany("INSERT INTO file_annotations (file_id, kind, key, value) VALUES (?, ?, ?, ?)",
                        [(file_id, *a) for a in info["annotations"]])
    if "text" in info:
        con.execute("INSERT OR REPLACE INTO aux_content (file_id, content) VALUES (?, ?)", (file_id, info["text"]))


def save(con, file_id, path):
    write(con, file_id, read(path))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -m scraping.extract.metadata path/to/image.ome.tiff")
    fields, annotations = read_image(sys.argv[1])
    fields.pop("ome_xml", None)
    for key, value in fields.items():
        if value is not None:
            print(f"{key:24} {value}")
    print(f"\n{len(annotations)} annotations:")
    for kind, key, value in annotations:
        print(f"  [{kind}] {key} = {value}")
