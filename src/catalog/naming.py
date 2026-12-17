import re
from pathlib import PurePosixPath

STUDY = re.compile(r"^Study_(\d+)$", re.IGNORECASE)
INPUT = re.compile(r"^images?_(\d+)_(BF|PC|DIC|Phase)_z(\d+)\.ome\.tiff?$", re.IGNORECASE)
# LMC1 targets are one best-focus image (image_1_Nucleus.ome.tiff), LMC2 targets z-stacks (image_1_Nucleus_z3...)
TARGET = re.compile(r"^images?_(\d+)_(Nucleus|Mitochondria|Tubulin|Actin)(?:_z(\d+))?\.ome\.tiff?$", re.IGNORECASE)


def channel_name(raw):
    name = raw.strip().upper()
    if name == "PHASE":
        return "PC"
    return name if name in ("BF", "PC", "DIC") else name.capitalize()


def parse(rel_path):
    parts = PurePosixPath(rel_path).parts
    study = next((int(m[1]) for p in parts[:-1] if (m := STUDY.match(p))), None)
    info = {"study": study, "image": None, "role": "aux", "modality": None, "organelle": None, "z": None}
    name = parts[-1]
    if m := INPUT.match(name):
        info.update(image=int(m[1]), role="input", modality=channel_name(m[2]), z=int(m[3]))
    elif m := TARGET.match(name):
        info.update(image=int(m[1]), role="target", organelle=m[2].capitalize(),
                    z=int(m[3]) if m[3] is not None else None)
    elif name.lower().endswith((".tif", ".tiff")):
        info["role"] = "image"                    # a TIFF that doesn't follow the naming scheme
    return info
