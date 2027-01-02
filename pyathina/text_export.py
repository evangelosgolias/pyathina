"""1D datasets as text files: one or several in a file, with tabs or commas
(File > Export > Export Profiles…, the console's Export)."""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from pyathina.energy_calibration import unlike_energies
from pyathina.experiment import ExperimentItem
from pyathina.formatting import attrs_unit, no_unit, python_scalar, same_unit, storable
from pyathina.models import same_places
from pyathina.text_spectra import title_of
from pyathina.tiff_export import replaced_together


TEXT_EXPORT_VERSION = 1
TABLE_EXPORT_VERSION = 2  # several curves in a file, or with commas


def _json_compatible(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_compatible(python_scalar(value))
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, dict):
        return {
            str(key): _json_compatible(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _header_line(key: str, value: Any) -> str:
    encoded = json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"# {key}: {storable(encoded)}"


def _coordinate_label(name: str, attrs: dict[str, Any]) -> str:
    label = str(attrs.get("long_name", name))
    units = str(attrs.get("units", "")).strip()
    return f"{label} ({units})" if units else label


@dataclass(frozen=True)
class TextFormat:
    """How curves are written. ``pairs``: a column of x for each, not one for
    all; ``csv``: with commas, not tabs."""

    pairs: bool = False
    csv: bool = False
    names: bool = True
    units: bool = True
    metadata: bool = False

    @property
    def suffix(self) -> str:
        return ".csv" if self.csv else ".txt"


@dataclass
class Curve:
    """A 1D dataset to write. ``name``: that of its column; ``dataset`` and
    ``kind``: its own, for the metadata."""

    name: str
    profile: xr.DataArray
    dataset: str = ""
    kind: str = ""

    @property
    def axis(self) -> xr.DataArray:
        return self.profile[self.profile.dims[0]]  # (0, 1, 2… without one)

    @property
    def x_name(self) -> str:
        return str(self.axis.attrs.get("long_name") or self.profile.dims[0])

    @property
    def x_units(self) -> str:
        return str(self.axis.attrs.get("units") or "").strip()

    @property
    def units(self) -> str:
        return str(self.profile.attrs.get("units") or "").strip()

    @property
    def is_complex(self) -> bool:
        return np.iscomplexobj(self.profile)

    def numbers(self) -> list[np.ndarray]:
        """x and the values: of complex ones a column of real and one of
        imaginary parts, as Igor saves them."""
        values = np.asarray(self.profile.values)
        return [np.asarray(self.axis.values), *((values.real, values.imag) if self.is_complex else (values,))]

    def value_names(self) -> list[str]:
        # (Igor's tables name them wave.d.real and wave.d.imag.)
        return [f"{self.name}.real", f"{self.name}.imag"] if self.is_complex else [self.name]


# A number that can be taken for one with its thousands apart: 1.125.
_LIKE_THOUSANDS = re.compile(r"-?[1-9]\d{0,2}\.\d{3}")


def _cells(values: np.ndarray, rows: int | None) -> list[str]:
    """Numbers, or the first ``rows`` of them, as text: the fewest digits that
    give the same number back. (Whole numbers as such: beyond 2⁵³ a float does
    not hold them all.)"""
    if values.dtype.kind in "iu":
        return [str(value) for value in values[:rows].tolist()]
    values = values.astype(np.float64)
    cells = [repr(value).removesuffix(".0") for value in values[:rows].tolist()]
    broken = values[np.isfinite(values) & (values != np.floor(values))]
    if broken.size and all(_LIKE_THOUSANDS.fullmatch(repr(float(value))) for value in broken):
        # Nothing in the column tells that 1.125 is not 1125, neither the text
        # reader nor a spreadsheet with decimal commas; 1.1250 does.
        cells = [f"{cell}0" if "." in cell else cell for cell in cells]
    return cells


def _title(name: str, units: str, form: TextFormat) -> str:
    """The text above a column, on one line."""
    name, units = (" ".join(storable(text).split()) for text in (name, units))
    return title_of(name or "value", units) if form.units else name or "value"


def _alone(curves: Sequence[Curve], form: TextFormat) -> bool:
    """Whether the file is one that the text reader takes as it was written,
    by its header: a curve alone, with tabs and metadata."""
    return form.metadata and not form.csv and len(curves) == 1


def _header(curves: Sequence[Curve], form: TextFormat) -> Iterator[str]:
    def about(curve: Curve) -> dict[str, Any]:
        return {
            "name": curve.dataset or curve.name,
            "kind": curve.kind,
            "dimension": curve.profile.dims[0],
            "axis_attrs": dict(curve.axis.attrs),
            "metadata": dict(curve.profile.attrs),
            **({"values": "complex"} if curve.is_complex else {}),
        }

    if _alone(curves, form):
        yield _header_line("pyathina_text_export", TEXT_EXPORT_VERSION)
        yield _header_line("data_type", "profile")
        yield from (_header_line(key, value) for key, value in about(curves[0]).items())
        return
    yield _header_line("pyathina_text_export", TABLE_EXPORT_VERSION)
    for curve in curves:
        # (Programs, and the text reader, end a line at these signs.)
        yield re.sub("[\x85\u2028\u2029]", lambda sign: f"\\u{ord(sign[0]):04x}", _header_line("dataset", about(curve)))


def _titles(curves: Sequence[Curve], form: TextFormat) -> list[str]:
    if _alone(curves, form):
        # (As they are: the reader has the names and units from the header.)
        (curve,) = curves
        x_units, units = ({"units": one if form.units else ""} for one in (curve.x_units, curve.units))
        x_name = str(curve.axis.attrs.get("long_name", curve.profile.dims[0]))
        return [_coordinate_label(x_name, x_units), *(_coordinate_label(name, units) for name in curve.value_names())]
    titles = []
    for index, curve in enumerate(curves):
        if form.pairs and len(curves) > 1:
            # (By this the text reader knows such a file.)
            titles.append(_title(f"{curve.name}: {curve.x_name}", curve.x_units, form))
        elif index == 0:
            titles.append(_title(curve.x_name, curve.x_units, form))
        titles += [_title(name, curve.units, form) for name in curve.value_names()]
    return titles


def curve_lines(curves: Sequence[Curve], form: TextFormat, rows: int | None = None) -> Iterator[str]:
    """The lines of a file with ``curves``, or those down to its row ``rows``
    of numbers."""
    if form.metadata:
        yield from _header(curves, form)
    separator = "," if form.csv else "\t"
    if form.names:
        titles = _titles(curves, form)
        if form.csv:
            line = io.StringIO()
            csv.writer(line, lineterminator="").writerow(titles)
            yield line.getvalue()
        else:
            yield separator.join(titles)
    if _alone(curves, form):
        columns = [
            ["%d" % value if values.dtype.kind in "iu" else "%.17g" % value for value in values[:rows]]
            for values in curves[0].numbers()
        ]
    else:
        columns = [
            _cells(values, rows) for index, curve in enumerate(curves)
            for values in curve.numbers()[0 if form.pairs or not index else 1:]
        ]
    for row in zip_longest(*columns, fillvalue=""):
        yield separator.join(row)


def other_x(curve: Curve, first: Curve) -> str:
    """Why ``curve`` cannot stand over the x values of ``first``; "" when it
    can."""
    units = [attrs_unit(one.axis.attrs) for one in (curve, first)]
    if not any(map(no_unit, units)) and not same_unit(*units):
        return f"has its x in {units[0]}, {first.name} in {units[1]}"
    kinds = unlike_energies(curve.x_name, first.x_name)
    if kinds is not None:
        return f"is over the {kinds[0]}, {first.name} over the {kinds[1]}"
    return "" if same_places(curve.axis.values, first.axis.values) else f"has other x values than {first.name}"


def write_curves(files: Sequence[tuple[Path, Sequence[Curve]]], form: TextFormat) -> None:
    """Write all of ``files``; when one cannot be written, none."""
    for _path, curves in files:
        for curve in () if form.pairs else curves[1:]:
            if why := other_x(curve, curves[0]):
                raise ValueError(f"{curve.name} {why}.")
    with replaced_together(*(path for path, _curves in files)) as places:
        for beside, (_path, curves) in zip(places, files):
            with beside.open("w", encoding="utf-8", newline="\n") as handle:
                handle.writelines(f"{line}\n" for line in curve_lines(curves, form))


def export_profile_item_txt(
    item: ExperimentItem,
    path: str | Path,
) -> Path:
    """A saved profile as the console's Export writes it: in a .csv file under
    its name, in any other one with its metadata above it."""
    if item.profile is None or item.profile.ndim != 1:
        raise ValueError("The selected dataset is not a saved profile.")
    destination = Path(path).expanduser()
    as_csv = destination.suffix.casefold() == ".csv"
    name = item.name if as_csv else str(item.profile.name or "value")
    curve = Curve(name, item.profile, dataset=item.name, kind=item.kind)
    write_curves([(destination, [curve])], TextFormat(csv=as_csv, metadata=not as_csv))
    return destination
