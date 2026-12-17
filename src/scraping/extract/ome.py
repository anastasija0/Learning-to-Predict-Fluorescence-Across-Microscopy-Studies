import xml.etree.ElementTree as ET


def _tag(element):
    return element.tag.rsplit("}", 1)[-1]          # '{namespace}Pixels' -> 'Pixels'


def _attr(element, name, cast=str):
    value = None if element is None else element.get(name)
    if value is None or not value.strip():
        return None
    try:
        return cast(value.strip())            # strip: some files have 'Hoechst ' next to 'Hoechst'
    except ValueError:
        return None


def parse_ome(xml):
    root = ET.fromstring(xml)
    found = {}
    for element in root.iter():
        found.setdefault(_tag(element), []).append(element)

    def first(name):
        return (found.get(name) or [None])[0]

    image, pixels, channel, plane = first("Image"), first("Pixels"), first("Channel"), first("Plane")
    settings, microscope, detector = first("ObjectiveSettings"), first("Microscope"), first("Detector")
    objectives = found.get("Objective", [])
    objective = next((o for o in objectives if settings is not None and o.get("ID") == settings.get("ID")),
                     objectives[0] if objectives else None)
    description = next((e.text for e in (image if image is not None else []) if _tag(e) == "Description"), None)
    date = first("AcquisitionDate")

    fields = {
        "size_x": _attr(pixels, "SizeX", int), "size_y": _attr(pixels, "SizeY", int),
        "size_z": _attr(pixels, "SizeZ", int), "size_c": _attr(pixels, "SizeC", int),
        "size_t": _attr(pixels, "SizeT", int),
        "dim_order": _attr(pixels, "DimensionOrder"), "pixel_type": _attr(pixels, "Type"),
        "phys_x": _attr(pixels, "PhysicalSizeX", float), "phys_y": _attr(pixels, "PhysicalSizeY", float),
        "phys_z": _attr(pixels, "PhysicalSizeZ", float),
        "image_name": _attr(image, "Name"), "image_description": description,
        "acquired_at": (date.text or "").strip() or None if date is not None else None,
        "channel_name": _attr(channel, "Name"), "fluor": _attr(channel, "Fluor"),
        "illumination": _attr(channel, "IlluminationType"), "contrast_method": _attr(channel, "ContrastMethod"),
        "acquisition_mode": _attr(channel, "AcquisitionMode"),
        "excitation_wl": _attr(channel, "ExcitationWavelength", float),
        "emission_wl": _attr(channel, "EmissionWavelength", float),
        "wl_unit": _attr(channel, "ExcitationWavelengthUnit") or _attr(channel, "EmissionWavelengthUnit"),
        "exposure_time": _attr(plane, "ExposureTime", float), "exposure_unit": _attr(plane, "ExposureTimeUnit"),
        "position_z": _attr(plane, "PositionZ", float), "the_z": _attr(plane, "TheZ", int),
        "microscope_manufacturer": _attr(microscope, "Manufacturer"),
        "microscope_model": _attr(microscope, "Model"), "microscope_type": _attr(microscope, "Type"),
        "objective_manufacturer": _attr(objective, "Manufacturer"), "objective_model": _attr(objective, "Model"),
        "objective_mag": _attr(objective, "NominalMagnification", float),
        "objective_na": _attr(objective, "LensNA", float), "immersion": _attr(objective, "Immersion"),
        "working_distance": _attr(objective, "WorkingDistance", float),
        "refractive_index": _attr(settings, "RefractiveIndex", float),
        "detector_model": _attr(detector, "Model"), "detector_type": _attr(detector, "Type"),
    }
    for axis in "xyz":   # OME's default unit is µm when a size is given without one
        if fields[f"phys_{axis}"] is not None:
            fields[f"phys_{axis}_unit"] = _attr(pixels, f"PhysicalSize{axis.upper()}Unit") or "µm"

    annotations = []
    for map_annotation in found.get("MapAnnotation", []):      # the dataset's own key/values
        for m in map_annotation.iter():
            if _tag(m) == "M":
                annotations.append(("map", m.get("K"), (m.text or "").strip()))
    for original in found.get("OriginalMetadata", []):         # the microscope vendor's settings
        pair = {_tag(c): (c.text or "").strip() for c in original}
        annotations.append(("original", pair.get("Key"), pair.get("Value")))
    for comment in found.get("CommentAnnotation", []):
        for value in comment:
            if _tag(value) == "Value":
                annotations.append(("comment", None, (value.text or "").strip()))

    # No best focus here: the OME-XML has none. It comes from the organisers' best_focus.tsv (catalog/focus.py).
    return fields, annotations
