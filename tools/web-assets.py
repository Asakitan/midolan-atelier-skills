"""Pack the three approved GLBs for the unlit web viewer (Python stdlib only).

    python tools/web-assets.py MIDOLAN.glb GENTIAN.glb REEN.glb

This is not a general glTF optimizer. Never publish a new export without
reviewing its names, embedded artwork and distribution rights first.
"""
import argparse
import gzip
import json
from pathlib import Path
import re
import struct


DEST = Path(__file__).resolve().parents[1] / "docs" / "assets"
ROOTS = {"midolan": "ArmGuide", "gentian": "Gentian", "reen": "Reen"}
UNLIT = "KHR_materials_unlit"
RUNTIME = {
    "ink_color_linear", "ink_width_grid", "stage_length_m", "atelier_edition", "cel_views",
    "eye_radius_m", "iris_distance", "iris_radius", "neutral_axis", "rest_cant_deg",
    "drawing_ipd", "sphere_radius_m", "eye_line_m", "cranium_origin_m",
    "chart_units_to_metres", "frontal_spacing",
}


def unpack(data):
    magic, version, size, length, tag = struct.unpack_from("<4sIII4s", data)
    if (magic, version, size, tag) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected GLB 2.0")
    doc = json.loads(data[20:20 + length])
    binary = data[28 + length:]
    if struct.unpack_from("<I4s", data, 20 + length) != (len(binary), b"BIN\0"):
        raise ValueError("Expected one BIN chunk")
    return doc, binary


def pack(doc, binary):
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary),
                        len(header), b"JSON") + header
            + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def clean_png(data):
    # Keep the compressed pixels and colour space verbatim, not EXIF or text.
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Expected embedded PNG")
    result = bytearray(data[:8])
    pos = 8
    while pos < len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 12 + length
        if tag in (b"IHDR", b"sRGB", b"gAMA", b"cHRM", b"PLTE", b"tRNS", b"IDAT", b"IEND"):
            result.extend(data[pos:end])
        if tag == b"IEND" and end == len(data):
            return result
        pos = end
    raise ValueError("Incomplete PNG")


def objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from objects(child)


def prepare(doc, binary, root):
    if (root not in {n["name"] for n in doc["nodes"]} or len(doc["buffers"]) != 1
            or set(doc.get("extensionsUsed", [])) - {UNLIT}):
        raise ValueError(f"Expected the approved self-contained {root} export")
    doc["asset"] = {"version": "2.0"}
    doc.pop("cameras", None)
    for node in doc["nodes"]:
        node.pop("camera", None)
    for group, keys in (("nodes", RUNTIME), ("meshes", {"targetNames"})):
        for obj in doc[group]:
            extra = obj.pop("extras", {})
            keep = {k: v for k, v in extra.items() if k in keys}
            if keep:
                obj["extras"] = keep
    for obj in objects(doc):
        if "uri" in obj or ("name" in obj and not re.fullmatch(r"[\w#.+ -]+", obj["name"])):
            raise ValueError("Review external reference or unexpected name")
        if not obj.get("extras", {}).keys() <= RUNTIME | {"targetNames"}:
            raise ValueError("Review unexpected metadata")

    # Only base colour feeds the cel pass. Keep shared images shared, e.g.
    # the two Gentian iris slots. Never renumber nodes, joints or accessors.
    doc["extensionsUsed"] = [UNLIT]
    textures, images = {}, {}
    for material in doc["materials"]:
        material["extensions"] = {UNLIT: {}}
        material.pop("normalTexture", None)
        pbr = material["pbrMetallicRoughness"]
        pbr.pop("metallicRoughnessTexture", None)
        if "baseColorTexture" in pbr:
            ref = pbr["baseColorTexture"]
            ref["index"] = textures.setdefault(ref["index"], len(textures))
    doc["textures"] = [doc["textures"][i] for i in textures]
    for texture in doc["textures"]:
        texture["source"] = images.setdefault(texture["source"], len(images))
    doc["images"] = [{"mimeType": "image/png", "bufferView": doc["images"][i]["bufferView"]}
                     for i in images]

    # Repack just the referenced ranges. Include sparse indices and values
    # (both are used by the eyelid morph targets); discard old BIN padding.
    png = {img["bufferView"] for img in doc["images"]}
    views = doc["bufferViews"]
    doc["bufferViews"] = []
    out, remap = bytearray(), {}
    refs = [o for o in objects(doc) if "bufferView" in o]
    for i in sorted({ref["bufferView"] for ref in refs}):
        view = views[i]
        start = view.get("byteOffset", 0)
        chunk = binary[start:start + view["byteLength"]]
        if view["buffer"] != 0 or len(chunk) != view["byteLength"]:
            raise ValueError("Invalid buffer view")
        if i in png:
            chunk = clean_png(chunk)
        remap[i] = len(doc["bufferViews"])
        doc["bufferViews"].append(dict(view, byteOffset=len(out), byteLength=len(chunk)))
        out.extend(chunk)
        out.extend(b"\0" * (-len(out) % 4))
    for ref in refs:
        ref["bufferView"] = remap[ref["bufferView"]]
    doc["buffers"] = [{"byteLength": len(out)}]
    return pack(doc, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for slug in ROOTS:
        parser.add_argument(slug, type=Path)
    paths = vars(parser.parse_args())
    DEST.mkdir(parents=True, exist_ok=True)
    for slug, root in ROOTS.items():
        source = paths[slug].read_bytes()
        runtime = prepare(*unpack(source), root)
        compressed = gzip.compress(runtime, compresslevel=9, mtime=0)
        target = DEST / (slug + ".glb.gz")
        target.write_bytes(compressed)
        print(f"{target.name}: {len(source):,} -> {len(runtime):,} -> {len(compressed):,} bytes")


if __name__ == "__main__":
    main()
