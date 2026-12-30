"""The STXM tab: optical density with I₀ from an area, a value or a dataset, the
element map of two layers, and the spectrum of an area. The reference fit:
:mod:`pyathina.app_stxm_fit`. MainWindow takes these methods from
:class:`STXMMixin`.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina import complex_data
from pyathina.angle_histogram import area_selection
from pyathina.experiment import ExperimentItem
from pyathina.models import ImageStack, ev_in
from pyathina.stack_display import StackDisplayWindow
from pyathina.stxm import (
    STXM_METADATA_KEY,
    element_map_stack,
    i0_from_mask,
    layers_of_few_counts,
    match_i0_spectrum,
    od_stack,
)


class STXMMixin:
    """The STXM tab: optical density, element map and spectrum."""

    def _stxm_dataset_choices(self) -> list[tuple[str, str]]:
        """Datasets that can give I₀: images, stacks and saved spectra."""
        items = [
            item
            for item in self.experiment.items()
            if (item.is_image and item.stack is not None and not item.is_4d)
            or item.profile is not None
        ]
        return list(zip(self.experiment.list_names(items), (item.item_id for item in items)))

    def _stxm_i0_from_dataset(self, target: ExperimentItem) -> tuple[np.ndarray, dict]:
        reference = self.experiment.get(self.processing.stxm_i0_dataset_id())
        if reference is None:
            raise ValueError("Pick the I₀ dataset in the STXM tab.")
        if reference.item_id == target.item_id:
            raise ValueError("The I₀ dataset is the target itself.")
        if complex_data.is_complex(reference.profile if reference.stack is None else reference.stack.data):
            raise ValueError(
                f"{reference.name} holds complex values. I₀ is an intensity: for a ptychography object, the "
                "magnitude squared |z|². Make it with Extract to dataset… in the Show as box, then pick that dataset."
            )
        if reference.profile is not None:
            profile = reference.profile
            axis = profile.dims[0]
            values = self._profile_values(reference)
            if axis in profile.coords:
                values = self._values_by_layer(values, profile.coords[axis], reference, target, "I₀ spectrum")
        elif reference.stack is not None and not reference.is_4d:
            # Read a layer at a time, not copied; by energy, as a spectrum (a
            # stack at other energies was divided by layer by layer), but not
            # by time, say, where another series can begin at another one: only
            # turned round where it was scanned the other way (a field).
            units = str(reference.stack.axis_units("z") or "").strip()
            turned = reference.stack.along(target.stack, layers=not ev_in(units))
            in_order = np.arange(turned.n_images)
            order = in_order
            if ev_in(units) and turned.n_images > 1:  # (one image is for every layer)
                order = match_i0_spectrum(order, turned.z_coords, units, target.stack, "I₀ stack", name=turned.axis_label("z")).astype(int)
            if np.array_equal(order, in_order):
                values = turned.data
            elif np.array_equal(order, in_order[::-1]):
                values = turned.data[::-1]  # (not copied)
            else:
                values = turned.data[order]
        else:
            raise ValueError(f"{reference.name} cannot give I₀.")
        record = {
            "source": "dataset",
            "item_id": reference.item_id,
            "name": reference.name,
            "data_browser_path": self.experiment.item_path(reference.item_id),
        }
        return values, record

    def stxm_optical_density(self, *, show_errors: bool = True) -> ExperimentItem | None:
        """OD = −ln(I/I₀) of the target stack, saved as ``<name>_od`` and
        shown. I₀ comes from the STXM tab: an ROI on an empty area (drawn
        first, or drawn now), a value or a dataset."""
        context = self._active_context(show_message=show_errors, complex_ok=True)
        if context is None:
            return None
        item, display = context
        if self._refuse_complex_intensity(item, "Optical density", show_errors):
            return None
        if not isinstance(display, StackDisplayWindow):
            if show_errors:
                QMessageBox.information(
                    self, "Optical density", "Activate an image window first."
                )
            return None
        source = self.processing.stxm_i0_source()
        mask = None
        i0 = None
        try:
            if source == "roi":
                if area_selection(display.viewer) is None:
                    if show_errors:
                        self._arm_profile_drawing(
                            display,
                            "rectangle",
                            "stxm_od",
                            "Draw a rectangle on an area without sample: its "
                            "mean, layer by layer, is I₀.",
                        )
                    return None
                mask = np.asarray(display.viewer.selection_mask(), dtype=bool)
                i0_record = {
                    "source": "roi",
                    "geometry": display.viewer.selection_geometry(),
                    "pixels": int(np.count_nonzero(mask)),
                }
            elif source == "value":
                i0 = float(self.processing.spin_stxm_i0.value())
                i0_record = {"source": "value", "value": i0}
            else:
                i0, i0_record = self._stxm_i0_from_dataset(item)
            without_value = [0]
            few_counts = [0, 0]  # layers of few counts, layers
            # Each chunk's I₀ from the ROI, by chunk index (every chunk of
            # 4D data runs the shown one first).
            values_by_chunk: dict[int, list[float]] = {}

            def operation(stack: ImageStack) -> ImageStack:
                record = dict(i0_record)
                reference = i0
                if mask is not None:
                    reference = i0_from_mask(stack.data, mask)
                    record["values"] = [float(value) for value in reference]
                    info = stack.chunk_info
                    values_by_chunk[info.index if info is not None else 0] = record["values"]
                result, bad = od_stack(stack, reference, i0_record=record)
                without_value[0] += bad
                few_counts[0] += layers_of_few_counts(stack.data, reference)
                few_counts[1] += stack.n_images
                return result

            result = self._per_chunk(item, operation)
            if result.is_4d:
                # The chunks' results keep one chunk's record: give it every
                # chunk's I₀ values (by chunk) and pixels without a value.
                od_record = dict(result.data_array.attrs[STXM_METADATA_KEY])
                od_record["i0"] = dict(od_record["i0"])
                if values_by_chunk:
                    od_record["i0"]["values"] = [
                        values_by_chunk[index] for index in sorted(values_by_chunk)
                    ]
                od_record["pixels_without_value"] = int(without_value[0])
                result.data_array.attrs[STXM_METADATA_KEY] = od_record
        except ValueError as exc:
            if show_errors:
                QMessageBox.warning(self, "Optical density", str(exc))
            else:
                self.notify(f"Optical density: {exc}")
            return None
        self._record_image_operation(
            result,
            item,
            "optical_density",
            function_name="optical_density",
            i0_source=source,
            **({"layers_with_many_values_below_25": few_counts[0]} if few_counts[0] else {}),
        )
        saved = self._save_derived_image(
            result, name=f"{item.name}_od", kind="optical density"
        )
        message = f"Saved the optical density of {item.name} as {saved.name}."
        if few_counts[0]:
            layers = f" on {few_counts[0]} of {few_counts[1]} layers" if few_counts[1] > 1 else ""
            message += (
                f" Photon counts below 25 make the mean OD too high (many pixels{layers}, "
                "if the values are counts): bin the intensities first."
            )
        if without_value[0]:
            message += (
                f" {without_value[0]} pixel values where I or I₀ is not "
                "positive have no OD."
            )
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(message)
        return saved

    def stxm_element_map(self) -> ExperimentItem | None:
        """OD(on-edge) − OD(pre-edge) of the target (or −ln(I_on/I_pre) of
        intensities), with the layers set in the STXM tab; saved as
        ``<name>_map`` and shown."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return None
        item, _display = context
        if self._refuse_complex_intensity(item, "Element map"):
            return None
        pre, on, width = self.processing.stxm_layers()
        source = self.processing.stxm_map_source()
        try:
            result = self._per_chunk(
                item,
                lambda stack: element_map_stack(stack, pre, on, width, source=source),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Element map", str(exc))
            return None
        self._record_image_operation(
            result,
            item,
            "element_map",
            function_name="element_map",
            pre_edge_layer=int(pre),
            on_edge_layer=int(on),
            average_width=int(width),
            map_source=source,
        )
        saved = self._save_derived_image(
            result, name=f"{item.name}_map", kind="element map"
        )
        self.display_experiment_item(saved.item_id)
        message = f"Saved the element map of {item.name} as {saved.name}."
        empty = int(np.count_nonzero(np.isnan(result.data)))
        if empty:
            message += f" {empty} pixels are empty: they have no value, or no light, on a layer used."
        self.statusBar().showMessage(message)
        return saved

    def stxm_spectrum(self) -> None:
        """The spectrum of the ROI on the target (the Z-profile): the OD
        spectrum of an OD stack."""
        self.plot_z_profile()
