"""Reader and metadata conversion for Elmitec/UView DAT files."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO

import numpy as np

from pyathina.models import ev_in, recorded_ev_in, runs_one_way


FILE_HEADER_SIZE = 104
IMAGE_HEADER_SIZE = 288
RECIPE_BLOCK_SIZE = 128
VERSION_9_IMAGE_OFFSET = 16384

_FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)
_UNIT_CODES = {
    "0": "",
    "1": "V",
    "2": "mA",
    "3": "A",
    "4": "degC",
    "5": "K",
    "6": "mV",
    "7": "pA",
    "8": "nA",
    "9": "uA",
    "A": "mm",
    "B": "um",
    "C": "nm",
    "D": "kV",
}
ELMITEC_CANONICAL_METADATA_FIELDS = (
    "Start Voltage",
    "timestamp",
    "vertical_flip_applied",
    "Camera Exposure",
    "Micrometers X",
    "Micrometers Y",
    "Objective",
    "Obj.Stigm. A",
    "Obj.Stigm. B",
    "FOV",
    "FOV Rotation",
)
# Kept too when a file records them: the photon energy, for the binding energies
# of XPS profiles and Quantify's cross sections.
ELMITEC_RECORDED_METADATA_FIELDS = ("Photon Energy", "hv")


@dataclass
class ElmitecDAT:
    """Decoded DAT pixels, headers, metadata, warnings, and optional recipe."""
    data: np.ndarray
    file_header: dict[str, Any]
    image_metadata: list[dict[str, Any]]
    warnings: list[str]
    recipe: bytes | None = None


def _read_exact(handle: BinaryIO, size: int, label: str) -> bytes:
    data = handle.read(int(size))
    if len(data) != int(size):
        raise ValueError(
            f"Unexpected end of Elmitec DAT file while reading {label}: "
            f"expected {size} bytes, got {len(data)}."
        )
    return data


def _decode_text(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("cp1252", errors="replace").strip()


def _filetime_to_iso(value: int) -> str | None:
    if value <= 0:
        return None
    try:
        timestamp = _FILETIME_EPOCH + timedelta(microseconds=value / 10.0)
    except (OverflowError, ValueError):
        return None
    return timestamp.isoformat()


def _parse_file_header(raw: bytes) -> dict[str, Any]:
    if len(raw) != FILE_HEADER_SIZE:
        raise ValueError(f"Elmitec file header must be {FILE_HEADER_SIZE} bytes.")

    header = {
        "id": _decode_text(raw[:20]),
        "size": struct.unpack_from("<H", raw, 20)[0],
        "version": struct.unpack_from("<H", raw, 22)[0],
        "bits_per_pixel": struct.unpack_from("<H", raw, 24)[0],
        "camera_bits_per_pixel": None,
        "mcp_diameter_pixels": None,
        "horizontal_binning": None,
        "vertical_binning": None,
        "width": struct.unpack_from("<H", raw, 40)[0],
        "height": struct.unpack_from("<H", raw, 42)[0],
        "number_of_images": struct.unpack_from("<H", raw, 44)[0],
        "attached_recipe_size_raw": struct.unpack_from("<H", raw, 46)[0],
        "embedded_sequence_recipe_hex": None,
    }
    if header["version"] >= 8:
        header.update(
            {
                "camera_bits_per_pixel": struct.unpack_from("<H", raw, 26)[0],
                "mcp_diameter_pixels": struct.unpack_from("<H", raw, 28)[0],
                "horizontal_binning": raw[30],
                "vertical_binning": raw[31],
            }
        )
    if header["version"] == 6 and header["number_of_images"] > 1:
        header["embedded_sequence_recipe_hex"] = raw[48:104].hex()
    return header


def _processing_steps(value: int) -> list[str]:
    names = (
        "rotate_90",
        "mirror_x",
        "mirror_y",
        "reverse_z",
        "background_subtracted",
        "bad_pixel_replacement",
    )
    return [name for bit, name in enumerate(names) if value & (1 << bit)]


def _parse_image_header(raw: bytes) -> tuple[dict[str, Any], bytes]:
    if len(raw) != IMAGE_HEADER_SIZE:
        raise ValueError(f"Elmitec image header must be {IMAGE_HEADER_SIZE} bytes.")

    version = struct.unpack_from("<H", raw, 2)[0]
    if version == 4:
        header = {
            "size": struct.unpack_from("<H", raw, 0)[0],
            "version": version,
            "color_scale_low": None,
            "color_scale_high": None,
            "filetime": struct.unpack_from("<Q", raw, 8)[0],
            "timestamp": _filetime_to_iso(struct.unpack_from("<Q", raw, 8)[0]),
            "mask_x_shift": 0,
            "mask_y_shift": 0,
            "rotate_mask": 0,
            "fov_rotation_from_mask_degrees": 0,
            "attached_markup_size_raw": 0,
            "spin": struct.unpack_from("<h", raw, 24)[0],
            "leem_data_version_or_size": 1,
        }
        return header, raw[28:284]

    if version < 4:
        raise ValueError(
            f"Unsupported Elmitec image-header version {version}; "
            "versions 3 and older use a 48-byte layout."
        )

    rotate_mask = struct.unpack_from("<H", raw, 20)[0]
    rotate_mask_signed = struct.unpack_from("<h", raw, 20)[0]
    leem_data_value = struct.unpack_from("<H", raw, 26)[0]
    leem_data_version = leem_data_value & 0x0FFF
    metadata_size = 240 if version > 5 else 256

    header: dict[str, Any] = {
        "size": struct.unpack_from("<H", raw, 0)[0],
        "version": version,
        "color_scale_low": struct.unpack_from("<h", raw, 4)[0],
        "color_scale_high": struct.unpack_from("<h", raw, 6)[0],
        "filetime": struct.unpack_from("<Q", raw, 8)[0],
        "timestamp": _filetime_to_iso(struct.unpack_from("<Q", raw, 8)[0]),
        "mask_x_shift": struct.unpack_from("<h", raw, 16)[0],
        "mask_y_shift": struct.unpack_from("<h", raw, 18)[0],
        "rotate_mask": rotate_mask,
        "fov_rotation_from_mask_degrees": rotate_mask_signed >> 6,
        "attached_markup_size_raw": struct.unpack_from("<H", raw, 22)[0],
        "spin": struct.unpack_from("<h", raw, 24)[0],
        "leem_data_version_or_size": leem_data_version,
    }

    if version > 5:
        desired_rotation = struct.unpack_from("<h", raw, 280)[0]
        rotation_fraction = raw[273] if version >= 7 else 0
        if desired_rotation < 0:
            desired_rotation_value = desired_rotation - rotation_fraction / 100.0
        else:
            desired_rotation_value = desired_rotation + rotation_fraction / 100.0
        applied_processing = raw[268]
        header.update(
            {
                "applied_processing": applied_processing,
                "applied_processing_steps": _processing_steps(applied_processing),
                "gray_adjust_zone": raw[269],
                "background_value": struct.unpack_from("<H", raw, 270)[0],
                "desired_rendering": raw[272],
                "desired_rotation_fraction": rotation_fraction,
                "rendering_argument_short": struct.unpack_from("<h", raw, 274)[0],
                "rendering_argument_float": struct.unpack_from("<f", raw, 276)[0],
                "desired_rotation_degrees": round(desired_rotation_value, 2),
                "rotation_offset": struct.unpack_from("<h", raw, 282)[0],
                "image_height_in_header": struct.unpack_from("<H", raw, 284)[0],
                "image_width_in_header": struct.unpack_from("<H", raw, 286)[0],
            }
        )

    return header, raw[28 : 28 + metadata_size]


def _looks_like_image_header(raw: bytes) -> bool:
    if len(raw) < 4:
        return False
    size, version = struct.unpack_from("<HH", raw, 0)
    return size == IMAGE_HEADER_SIZE and 4 <= version <= 64


def _markup_storage_size(valid_size: int) -> int:
    if valid_size <= 0:
        return 0
    return 128 * (valid_size // 128 + 1)


def _read_c_string(
    block: bytes,
    position: int,
    *,
    maximum_length: int,
    label: str,
) -> tuple[str, int]:
    limit = min(len(block), position + maximum_length + 1)
    end = block.find(b"\x00", position, limit)
    if end < 0:
        raise ValueError(f"Missing terminator for {label} at LEEM byte {position}.")
    return block[position:end].decode("cp1252", errors="replace"), end + 1


def _require(block: bytes, position: int, size: int, label: str) -> None:
    if position < 0 or position + size > len(block):
        raise ValueError(
            f"Truncated {label} at LEEM byte {position}: "
            f"need {size} bytes, {len(block) - position} remain."
        )


def _put_parameter(
    parameters: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    name: str,
    value: Any,
    units: str = "",
    source: int,
    displayed: bool,
    **extra: Any,
) -> None:
    entry = {
        "value": value,
        "units": units,
        "source": int(source),
        "displayed": bool(displayed),
    }
    entry.update(extra)
    records.append({"name": name, **entry})
    existing = parameters.get(name)
    if existing is None:
        parameters[name] = entry
    elif isinstance(existing, list):
        existing.append(entry)
    else:
        parameters[name] = [existing, entry]


def _decode_numeric_status(value: float) -> tuple[float | None, str | None]:
    if value == -999.0:
        return None, "off"
    if value >= 99999.7:
        return None, "local"
    if value >= 99998.7:
        return None, "fault"
    if value >= 99997.7:
        return None, "unassigned"
    return float(value), None


def _parse_fov(text: str) -> tuple[float | None, str]:
    normalized = text.replace("\xb5", "u").replace("\u03bc", "u")
    # The name of a preset, typed by hand: with a decimal comma too ("2,5 um"
    # was 5 µm), but not one without a digit before it: "LEEM,10um" is 10 µm.
    # "1,000 nm" is not certain: the axes stay in pixels.
    match = re.search(
        r"([-+]?(?:\d+(?:[.,]\d*)?|\.\d+))\s*(um|nm|mm)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if match is None or re.search(r"[1-9]\d*,\d{3}$", match.group(1)):
        return None, ""
    return float(match.group(1).replace(",", ".")), match.group(2).lower()


def _parse_leem_block(
    block: bytes,
    *,
    leem_data_version: int,
    block_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], str | None]:
    parameters: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    position = 0
    unparsed_hex: str | None = None

    try:
        while position < len(block):
            tag_position = position
            raw_source = block[position]
            position += 1
            if raw_source == 0xFF:
                remaining = block[position:]
                if not remaining or all(value in {0x00, 0xFF} for value in remaining):
                    break
                continue

            displayed = (raw_source & 0x80) == 0
            source = raw_source & 0x7F

            if source < 100:
                field, position = _read_c_string(
                    block,
                    position,
                    maximum_length=16,
                    label="module name",
                )
                unit = ""
                if field and field[-1] in _UNIT_CODES:
                    unit = _UNIT_CODES[field[-1]]
                    field = field[:-1].rstrip()
                elif field.upper().startswith("MCP"):
                    unit = "kV"
                _require(block, position, 4, "module value")
                raw_value = struct.unpack_from("<f", block, position)[0]
                position += 4
                value, status = _decode_numeric_status(raw_value)
                _put_parameter(
                    parameters,
                    records,
                    name=field or f"module_{source}",
                    value=value,
                    units=unit,
                    source=source,
                    displayed=displayed,
                    status=status,
                    raw_value=float(raw_value),
                )
                continue

            if source == 100:
                _require(block, position, 8, "micrometer coordinates")
                x_value, y_value = struct.unpack_from("<ff", block, position)
                position += 8
                _put_parameter(
                    parameters,
                    records,
                    name="Micrometers X",
                    value=float(x_value),
                    units="mm",
                    source=source,
                    displayed=displayed,
                )
                _put_parameter(
                    parameters,
                    records,
                    name="Micrometers Y",
                    value=float(y_value),
                    units="mm",
                    source=source,
                    displayed=displayed,
                )
            elif source == 101:
                value, position = _read_c_string(
                    block, position, maximum_length=16, label="legacy FOV"
                )
                numeric, units = _parse_fov(value)
                _put_parameter(
                    parameters,
                    records,
                    name="FOV",
                    value=numeric if numeric is not None else value,
                    units=units,
                    source=source,
                    displayed=displayed,
                    text=value,
                )
            elif source in {102, 103}:
                _require(block, position, 4, "legacy pressure gauge")
                value = struct.unpack_from("<f", block, position)[0]
                position += 4
                _put_parameter(
                    parameters,
                    records,
                    name=f"Gauge {source - 101}",
                    value=float(value),
                    units="torr",
                    source=source,
                    displayed=displayed,
                )
            elif source == 104:
                _require(block, position, 4, "camera exposure")
                exposure = struct.unpack_from("<f", block, position)[0]
                position += 4
                extra: dict[str, Any] = {}
                if leem_data_version >= 2:
                    _require(block, position, 2, "camera averaging")
                    averaging_control = int(block[position])
                    averaged_image_count = int(block[position + 1])
                    position += 2
                    if averaging_control == 0:
                        averaging_state = "off"
                    elif averaging_control == 0xFF:
                        averaging_state = "sliding"
                    else:
                        averaging_state = "on"
                    extra.update(
                        {
                            "averaging_control_raw": averaging_control,
                            "averaging_state": averaging_state,
                            "averaged_image_count": averaged_image_count,
                        }
                    )
                _put_parameter(
                    parameters,
                    records,
                    name="Camera Exposure",
                    value=float(exposure),
                    units="s",
                    source=source,
                    displayed=displayed,
                    **extra,
                )
            elif source == 105:
                title, position = _read_c_string(
                    block, position, maximum_length=16, label="image title"
                )
                _put_parameter(
                    parameters,
                    records,
                    name="Image Title",
                    value=title,
                    source=source,
                    displayed=displayed,
                )
            elif (106 <= source <= 109) or (120 <= source <= 127):
                label, position = _read_c_string(
                    block, position, maximum_length=16, label="gauge label"
                )
                units, position = _read_c_string(
                    block, position, maximum_length=4, label="gauge units"
                )
                _require(block, position, 4, "gauge value")
                value = struct.unpack_from("<f", block, position)[0]
                position += 4
                _put_parameter(
                    parameters,
                    records,
                    name=label or f"Gauge {source}",
                    value=float(value),
                    units=units,
                    source=source,
                    displayed=displayed,
                )
            elif source == 110:
                text, position = _read_c_string(
                    block, position, maximum_length=16, label="FOV"
                )
                _require(block, position, 4, "FOV calibration factor")
                calibration = struct.unpack_from("<f", block, position)[0]
                position += 4
                numeric, units = _parse_fov(text)
                _put_parameter(
                    parameters,
                    records,
                    name="FOV",
                    value=numeric if numeric is not None else text,
                    units=units,
                    source=source,
                    displayed=displayed,
                    text=text,
                    calibration_factor=float(calibration),
                )
            elif source == 111:
                _require(block, position, 8, "theta and phi")
                theta, phi = struct.unpack_from("<ff", block, position)
                position += 8
                _put_parameter(
                    parameters,
                    records,
                    name="Theta",
                    value=float(theta),
                    units="degree",
                    source=source,
                    displayed=displayed,
                )
                _put_parameter(
                    parameters,
                    records,
                    name="Phi",
                    value=float(phi),
                    units="degree",
                    source=source,
                    displayed=displayed,
                )
            elif source == 112:
                _require(block, position, 2, "spin")
                value = struct.unpack_from("<H", block, position)[0]
                position += 2
                _put_parameter(
                    parameters,
                    records,
                    name="Spin",
                    value="up" if value else "down",
                    source=source,
                    displayed=displayed,
                    raw_value=int(value),
                )
            elif source == 113:
                _require(block, position, 4, "FOV rotation")
                value = struct.unpack_from("<f", block, position)[0]
                position += 4
                _put_parameter(
                    parameters,
                    records,
                    name="FOV Rotation",
                    value=float(value),
                    units="degree",
                    source=source,
                    displayed=displayed,
                )
            elif source == 114:
                _require(block, position, 2, "mirror state")
                value = struct.unpack_from("<h", block, position)[0]
                position += 2
                _put_parameter(
                    parameters,
                    records,
                    name="Mirror State",
                    value=int(value),
                    source=source,
                    displayed=displayed,
                )
            elif source in {115, 116}:
                _require(block, position, 4, "MCP voltage")
                value = struct.unpack_from("<f", block, position)[0]
                position += 4
                _put_parameter(
                    parameters,
                    records,
                    name="MCP Screen" if source == 115 else "MCP Channel Plate",
                    value=float(value),
                    units="kV",
                    source=source,
                    displayed=displayed,
                )
            else:
                warnings.append(
                    f"Unknown variable-length LEEM source {source} "
                    f"(raw tag 0x{raw_source:02x}) at byte {tag_position} "
                    f"in {block_name}; retained the remaining bytes without guessing."
                )
                unparsed_hex = block[tag_position:].hex()
                break
    except (ValueError, struct.error) as exc:
        warnings.append(f"{block_name}: {exc}")
        unparsed_hex = block[tag_position:].hex()

    return parameters, records, warnings, unparsed_hex


def _parameter_entry(metadata: dict[str, Any], name: str) -> dict[str, Any] | None:
    parameters = metadata.get("leem_parameters", {})
    for key, entry in parameters.items():
        if key.casefold() == name.casefold():
            if isinstance(entry, list):
                return entry[0] if entry else None
            return entry
    return None


def _last_parameter_entry(
    metadata: dict[str, Any],
    name: str,
) -> dict[str, Any] | None:
    parameters = metadata.get("leem_parameters", {})
    for key, entry in parameters.items():
        if key.casefold() == name.casefold():
            if isinstance(entry, list):
                return entry[-1] if entry else None
            return entry
    return None


def _canonical_frame_metadata(
    metadata: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    canonical: dict[str, dict[str, Any]] = {}
    for name in ELMITEC_CANONICAL_METADATA_FIELDS:
        if name == "timestamp":
            canonical[name] = {
                "value": metadata.get("timestamp"),
                "units": "",
                "format": "ISO 8601",
            }
            continue
        if name == "vertical_flip_applied":
            canonical[name] = {
                "value": bool(metadata.get(name, False)),
                "units": "",
            }
            continue
        entry = _last_parameter_entry(metadata, name)
        canonical[name] = (
            dict(entry)
            if entry is not None
            else {"value": None, "units": ""}
        )
        canonical[name].setdefault("units", "")
    for name in ELMITEC_RECORDED_METADATA_FIELDS:
        entry = _last_parameter_entry(metadata, name)
        if entry is None:
            continue
        # A module "HV", in kV or without a unit, is the high voltage.
        units = str(entry.get("units") or "")
        if ev_in(units) or not units and (name != "hv" or "HV" not in metadata["leem_parameters"]):
            canonical[name] = {"units": "", **entry}
    return canonical


def build_elmitec_import_metadata(
    parsed: ElmitecDAT,
    source_path: str | Path,
) -> dict[str, Any]:
    """Return directly accessible DAT metadata with units preserved."""
    frames = [
        _canonical_frame_metadata(metadata)
        for metadata in parsed.image_metadata
    ]
    result: dict[str, Any] = {
        "source_filepath": str(Path(source_path)),
    }
    if not frames:
        result.update(
            {
                name: {"value": None, "units": ""}
                for name in ELMITEC_CANONICAL_METADATA_FIELDS
            }
        )
        return result
    if len(frames) == 1:
        result.update(frames[0])
        return result
    recorded = [name for name in ELMITEC_RECORDED_METADATA_FIELDS if any(name in frame for frame in frames)]
    for name in (*ELMITEC_CANONICAL_METADATA_FIELDS, *recorded):
        entries = [frame.get(name, {"value": None, "units": ""}) for frame in frames]
        units = [str(entry.get("units", "")) for entry in entries]
        result[name] = {
            "value": [entry.get("value") for entry in entries],
            "units": units[0] if len(set(units)) == 1 else units,
            "per_frame": entries,
        }
        if name == "timestamp":
            result[name]["format"] = "ISO 8601"
    return result


def _inclusive_axis(stop: float, size: int) -> np.ndarray:
    if int(size) <= 1:
        return np.zeros(max(1, int(size)), dtype=np.float64)
    return np.linspace(0.0, float(stop), int(size), dtype=np.float64)


def _fov_micrometers(metadata: dict[str, Any]) -> float | None:
    entry = _last_parameter_entry(metadata, "FOV")
    if entry is None or not isinstance(entry.get("value"), (int, float)):
        return None
    value = float(entry["value"])
    if not np.isfinite(value) or value <= 0.0:
        return None
    units = str(entry.get("units", "")).strip().casefold()
    factors = {
        "um": 1.0,
        "µm": 1.0,
        "μm": 1.0,
        "nm": 1e-3,
        "mm": 1e3,
    }
    factor = factors.get(units)
    return value * factor if factor is not None else None


def elmitec_fields_of_view(parsed: ElmitecDAT) -> list[float]:
    """The fields of view (µm) of the images, each once, in their order."""
    found: list[float] = []
    for metadata in parsed.image_metadata:
        value = _fov_micrometers(metadata)
        if value is not None and not any(np.isclose(value, other, rtol=1e-6, atol=0.0) for other in found):
            found.append(value)
    return found


def recorded_field_of_view(attrs: dict[str, Any]) -> float | None:
    """The one field of view (µm) that the metadata of a loaded file gives for
    all its images; None when they have none, or several."""
    entry = attrs.get("FOV")
    entries = entry.get("per_frame", [entry]) if isinstance(entry, dict) else []
    found = {_fov_micrometers({"leem_parameters": {"FOV": one}}) for one in entries} - {None}
    return found.pop() if len(found) == 1 else None


def covers_a_square(parsed: ElmitecDAT) -> bool:
    """Whether the images cover a square of the camera, so that the one field
    of view is that of x and of y: as many rows as columns, or fewer because
    more of them were binned into one. (Pixels of the camera that fill no
    binned one are left out: 1024 rows by 3 are 341.)"""
    _count, rows, columns = parsed.data.shape
    header = parsed.file_header
    across, down = header.get("horizontal_binning"), header.get("vertical_binning")
    return rows == columns or bool(across and down) and -across < columns * across - rows * down < down


def is_scanned(values: np.ndarray) -> bool:
    """Whether the values recorded with images go one way, up or down, as in a
    scan. Read back for images taken at one energy, they only scatter."""
    return np.unique(values).size > 1 and runs_one_way(values)


def nearly_one_value(values: np.ndarray, units: str) -> bool:
    """Whether voltages or energies recorded with images lie so close
    together, within 0.02 V or eV (20 mV), that they are readings of one
    value: no scan has such steps."""
    return bool(np.ptp(values) * (recorded_ev_in(units) or 1.0) <= 0.02)


def infer_elmitec_z_axis(
    image_metadata: list[dict[str, Any]],
) -> tuple[np.ndarray, str, str] | None:
    """Return a calibrated z axis inferred from per-image LEEM metadata: the
    first that is recorded, or when that is the same for all images (read back
    it may scatter by some mV) the next one that was scanned."""
    if not image_metadata:
        return None
    same_for_all = None
    for candidate in (
        "Start Voltage",
        "Start Energy",
        "Photon Energy",
        "Kinetic Energy",
        "Energy",
    ):
        entries = [
            _parameter_entry(metadata, candidate)
            for metadata in image_metadata
        ]
        if any(entry is None for entry in entries):
            continue
        values = [entry.get("value") for entry in entries if entry is not None]
        units = [str(entry.get("units", "")) for entry in entries if entry is not None]
        if (
            len(values) == len(image_metadata)
            and all(isinstance(value, (int, float)) for value in values)
            and len(set(units)) == 1
            and np.all(np.isfinite(np.asarray(values, dtype=np.float64)))
        ):
            axis = np.asarray(values, dtype=np.float64), candidate, units[0]
            if same_for_all is None:
                if len(values) == 1 or not nearly_one_value(axis[0], units[0]):
                    return axis
                # The start voltage of a scan of the photon energy, say.
                same_for_all = axis
            elif is_scanned(axis[0]) and not (nearly_one_value(axis[0], units[0]) and np.ptp(same_for_all[0]) > 0.0):
                return axis
    if same_for_all is not None and not runs_one_way(same_for_all[0]):
        values, *named = same_for_all  # only scatters: no axis
        return np.full(values.shape, np.median(values)), *named
    return same_for_all


def build_elmitec_axis_info(
    parsed: ElmitecDAT,
) -> dict[str, dict[str, Any]]:
    """Build calibrated x, y, and z coordinate descriptions."""
    nz, ny, nx = parsed.data.shape
    axis_info: dict[str, dict[str, Any]] = {
        "z": {
            "values": np.arange(nz, dtype=np.float64),
            "label": "layer",
            "units": "index",
        },
        # Without a field of view the axes are the pixel numbers (0, 1, 2,
        # …), as an Igor wave without scaling and as athina's other loaders:
        # they ran from 0 to the size, so pixel 512 of 1024 was at 512.5 px.
        "y": {
            "values": np.arange(ny, dtype=np.float64),
            "label": "y",
            "units": "px",
        },
        "x": {
            "values": np.arange(nx, dtype=np.float64),
            "label": "x",
            "units": "px",
        },
    }

    fov_um = _fov_micrometers(parsed.image_metadata[0])
    # Images of different fields of view have no scale in common: lengths on
    # the second one were those of the first. Of images that are not square
    # the file does not say which side the field of view is of: x and y had
    # pixels of different sizes.
    if fov_um is not None and len(elmitec_fields_of_view(parsed)) == 1 and covers_a_square(parsed):
        axis_info["x"] = {
            "values": _inclusive_axis(fov_um, nx),
            "label": "x",
            "units": "µm",
        }
        axis_info["y"] = {
            "values": _inclusive_axis(fov_um, ny),
            "label": "y",
            "units": "µm",
        }

    z_axis = infer_elmitec_z_axis(parsed.image_metadata)
    if z_axis is not None:
        values, label, units = z_axis
        if values.size == nz and (nz == 1 or np.unique(values).size > 1):
            axis_info["z"] = {
                "values": values,
                "label": label,
                "units": units,
            }

    return axis_info


def read_elmitec_dat(
    path: str | Path,
    *,
    flip_vertical: bool = True,
) -> ElmitecDAT:
    """Decode an Elmitec/UView DAT image or stack from disk."""
    """Read an Elmitec/UView DAT image or stack.

    The layout follows the supplied ConvertDATtoASCII C++ implementation:
    a 104-byte file header, optional 128-byte recipe, a 288-byte header for
    each frame, optional markup and extended LEEM blocks, then uint16 pixels.
    """
    path = Path(path)
    warnings: list[str] = []
    image_metadata: list[dict[str, Any]] = []

    with path.open("rb") as handle:
        file_header = _parse_file_header(
            _read_exact(handle, FILE_HEADER_SIZE, "file header")
        )
        file_version = int(file_header["version"])
        if file_version < 5:
            raise ValueError(
                f"Unsupported Elmitec DAT version {file_version}; "
                "the supplied C++ reader supports versions 5 and newer."
            )

        width = int(file_header["width"])
        height = int(file_header["height"])
        number_of_images = max(1, int(file_header["number_of_images"]))
        if width <= 0 or height <= 0:
            raise ValueError(
                f"Invalid Elmitec image dimensions: width={width}, height={height}."
            )
        if not str(file_header["id"]).startswith("UKSOFT2001"):
            warnings.append(
                f"Unexpected Elmitec file identifier {file_header['id']!r}; "
                "expected a value beginning with 'UKSOFT2001'."
            )
        if int(file_header["size"]) != FILE_HEADER_SIZE:
            warnings.append(
                f"File header reports size {file_header['size']}, "
                f"but this reader uses the documented {FILE_HEADER_SIZE}-byte layout."
            )
        if file_header["bits_per_pixel"] != 16:
            raise ValueError(
                f"Unsupported Elmitec pixel depth "
                f"{file_header['bits_per_pixel']}; only documented 16-bit images "
                "are currently supported."
            )

        attached_recipe_size = int(file_header["attached_recipe_size_raw"])
        recipe: bytes | None = None
        if file_version >= 7 and attached_recipe_size > 0:
            recipe = _read_exact(
                handle,
                RECIPE_BLOCK_SIZE,
                "attached recipe",
            )
        elif file_version == 6 and number_of_images > 1:
            recipe = bytes.fromhex(
                str(file_header["embedded_sequence_recipe_hex"])
            )
            next_bytes = handle.read(4)
            handle.seek(-len(next_bytes), 1)
            if not _looks_like_image_header(next_bytes):
                recipe = _read_exact(
                    handle,
                    RECIPE_BLOCK_SIZE,
                    "legacy external version-6 recipe",
                )
                warnings.append(
                    "File-header version 6 used an external 128-byte recipe "
                    "block as assumed by the supplied C++ converter, rather than "
                    "the embedded 56-byte recipe documented by Elmitec."
                )

        data = np.empty((number_of_images, height, width), dtype=np.uint16)
        for index in range(number_of_images):
            raw_image_header = _read_exact(
                handle, IMAGE_HEADER_SIZE, f"image header {index}"
            )
            frame_metadata, embedded_leem = _parse_image_header(raw_image_header)
            frame_warnings: list[str] = []
            if int(frame_metadata["size"]) != IMAGE_HEADER_SIZE:
                raise ValueError(
                    f"Frame {index} reports image-header size "
                    f"{frame_metadata['size']}; expected {IMAGE_HEADER_SIZE} bytes."
                )

            leem_data_version = int(frame_metadata["leem_data_version_or_size"])
            if leem_data_version <= 2:
                parameters, records, block_warnings, unparsed = _parse_leem_block(
                    embedded_leem,
                    leem_data_version=leem_data_version,
                    block_name=f"frame {index} embedded LEEM data",
                )
                frame_warnings.extend(block_warnings)
            else:
                parameters, records, unparsed = {}, [], None

            markup_size = _markup_storage_size(
                int(frame_metadata["attached_markup_size_raw"])
            )
            markup = (
                _read_exact(handle, markup_size, f"frame {index} markup")
                if markup_size
                else b""
            )
            if markup:
                frame_metadata["markup_bytes"] = len(markup)
                frame_metadata["markup_hex"] = markup.hex()

            if leem_data_version > 2:
                extended_leem = _read_exact(
                    handle,
                    leem_data_version,
                    f"frame {index} extended LEEM data",
                )
                parameters, records, block_warnings, unparsed = _parse_leem_block(
                    extended_leem,
                    leem_data_version=leem_data_version,
                    block_name=f"frame {index} extended LEEM data",
                )
                frame_warnings.extend(block_warnings)

            if file_version == 9 and handle.tell() < VERSION_9_IMAGE_OFFSET:
                handle.seek(VERSION_9_IMAGE_OFFSET)

            pixel_offset = handle.tell()
            pixels = np.fromfile(
                handle,
                dtype="<u2",
                count=width * height,
            )
            if pixels.size != width * height:
                raise ValueError(
                    f"Unexpected end of Elmitec DAT file while reading pixels "
                    f"for frame {index}: expected {width * height}, got {pixels.size}."
                )
            image = pixels.reshape(height, width)
            if flip_vertical:
                image = np.flipud(image)
            data[index] = image

            frame_metadata.update(
                {
                    "frame_index": index,
                    "pixel_data_offset": pixel_offset,
                    "vertical_flip_applied": bool(flip_vertical),
                    "leem_parameters": parameters,
                    "leem_records": records,
                }
            )
            if unparsed:
                frame_metadata["unparsed_leem_data_hex"] = unparsed
            if frame_warnings:
                frame_metadata["parser_warnings"] = frame_warnings
                warnings.extend(frame_warnings)
            image_metadata.append(frame_metadata)

    file_header["source_path"] = str(path)
    file_header["recipe_block_present"] = recipe is not None
    return ElmitecDAT(
        data=data,
        file_header=file_header,
        image_metadata=image_metadata,
        warnings=warnings,
        recipe=recipe,
    )
