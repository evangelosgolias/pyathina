from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace

import numpy as np
import pyqtgraph as pg
from PyQt6.QtGui import QAction, QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import QApplication, QLabel, QMenu

from pyathina.analysis import free_color, recorded_angle_period
from pyathina.curve_drag import CurveDrag
from pyathina.curve_drawing import CurveSample, ProfileCurve, place_text
from pyathina.curves_dialog import CurveOfGraph, CurvesDialog
from pyathina.energy_calibration import unlike_energies
from pyathina.figure_clipboard import make_copy_figure_button
from pyathina.formatting import attrs_unit, axis_unit, in_units, no_unit
from pyathina.graph_cursors import GraphCurve, GraphCursor, GraphCursors
from pyathina.graph_look import GraphLook, added_curve_keys
from pyathina.graph_menu import OF_CURVE, OrderedMenu
from pyathina.info_cursor import insert_bar_after, label_parts
from pyathina.plot_defaults import plot_defaults
from pyathina.plot_options import curve_in_view
from pyathina.profile_operations import PROFILE_CURVE_COLORS, on_same_points
from pyathina.profile_style import (
    AS_IT_IS,
    CurvePlace,
    ProfileCurveStyle,
    apply_profile_curve_style,
    load_profile_curve_style,
)
from pyathina.right_axis import RightAxis
from pyathina.theme import set_label_role
from pyathina.toolbar import ToolButton
from pyathina.ui_features import menu_text, say_in_window
from pyathina.window_titles import OwnTitle

# The Process ▾ menu of the profile windows: (key, text); "-" is a line.
# The main window connects each entry to this window's curve.
PROCESS_ACTIONS = (
    ("peak_fit", "Peak fitting…"),
    ("baseline", "Baseline…"),
    ("background", "Background (Shirley, Tougaard)…"),  # XPS curves only
    ("smooth", "Smooth…"),
    ("normalize", "Normalize…"),
    ("calibrate", "Calibrate energy…"),  # energy axes only
    ("-", ""),
    ("panel", "1D data processing panel"),
)


class ProfileGraphMixin(OwnTitle):
    """Shared appended-curve controls for 1D profile graph windows."""

    graph_kind = "saved"  # graphs of one kind share a default look
    _experiment: Callable | None = None  # where the datasets with errors are

    def _init_profile_graph_state(self) -> None:
        self._dropped_profiles: list[dict] = []
        self._profile_curve_styles: dict[str, ProfileCurveStyle] = {}
        self._hidden_curves: set[str] = set()  # of "main" and "comparison"
        self.curves_dialog: CurvesDialog | None = None
        # Preferences > Plots: the legend shows once there is a second
        # curve; this graph keeps the default it was made with.
        self._profile_legend_default = plot_defaults().legend
        self._had_profile_legend_entries = False
        self._legend_of_one: bool | None = None

    def _make_graph_look(self) -> None:
        """How the axes and the legend are drawn (:mod:`pyathina.graph_look`)."""
        self.legend.setSampleType(CurveSample)
        self.right_axis = RightAxis(self.plot_widget.getPlotItem(), self.plot_widget.marquee)
        self.graph_look = GraphLook(
            self, self.plot_widget.getPlotItem(), self.graph_kind, self.autoscale,
            legend=self.legend, curve_clicked=self._curve_double_clicked, curve_menu=self._menu_of_curve,
            legend_usual=lambda: self._profile_legend_default and self._has_profile_legend_entries(), right=self.right_axis,
        )
        self.graph_look.changed.connect(self.say_where_curves_are)  # (an axis turned round)
        for curve in (self.curve, getattr(self, "comparison_curve", None)):
            if curve is not None:  # (a live profile can get another number of points)
                curve.sigPlotChanged.connect(self._data_changed)

    def _data_changed(self, *_args) -> None:
        if self.errors_from():
            self.say_where_curves_are()

    def _main_curve_of(self, analysis_metadata, name: str) -> None:
        """The main curve is about to show this dataset."""
        source = (analysis_metadata or {}).get("source")
        source = source if isinstance(source, dict) else {}
        self.graph_look.curves_of({"main": str(source.get("item_id") or name)})

    def _curve_double_clicked(self, scene_pos) -> bool:
        """The Curves window for the curve there, if there is one."""
        if self.btn_measure_avg.isChecked():
            return False  # clicks set the lines of Spacing
        target = self.curve_at(scene_pos)
        if target:
            self.show_curves_dialog(target)
        return bool(target)

    def curve_at(self, scene_pos) -> str:
        """The curve drawn at a place of the scene, the uppermost; "": none."""
        return next((target for target in reversed(self.curves_upwards()) if self._profile_graph_curve_for_target(target).is_at(scene_pos)), "")

    def _create_profile_graph_controls(self) -> None:
        self.btn_curve_menu = ToolButton(
            "Curves", "curves", tooltip="Manage appended profile curves"
        )
        self.btn_curve_menu.setEnabled(False)
        self.curve_menu = QMenu(self.btn_curve_menu)
        self.btn_curve_menu.set_menu(self.curve_menu)

        self.btn_style = ToolButton(
            "Style", "style", tooltip="The Curves window: color, mode, line, markers, fill, offset and multiplier of each curve"
        )
        self.btn_copy_figure = make_copy_figure_button(
            lambda: self.plot_widget
        )
        self._create_process_menu()

    def _create_process_menu(self) -> None:
        """Process ▾: peak fitting, baseline, background, smoothing,
        normalization and energy calibration of this window's curve
        (``process_actions`` by key)."""
        self.btn_process = ToolButton(
            "Process", "peak",
            tooltip="Fit or process this curve: peak fitting, baseline, "
            "background, smoothing, normalization, energy calibration",
        )
        self.process_menu = QMenu(self.btn_process)
        self.process_menu.setToolTipsVisible(True)
        self.process_actions: dict[str, QAction] = {}
        for key, text in PROCESS_ACTIONS:
            if key == "-":
                self.process_menu.addSeparator()
                continue
            self.process_actions[key] = self.process_menu.addAction(text)
        self.btn_process.set_menu(self.process_menu)

    def make_info_cursor(self) -> GraphCursor:
        """Cursor A of the graph's cursors A to D (⌘I; see
        pyathina.graph_cursors)."""
        central = self.centralWidget()
        cursors = GraphCursors(
            self.plot_widget.getPlotItem(),
            self._info_cursor_curves,
            self.right_axis.view,
            keys_widget=self,
            bar_parent=central,
        )
        insert_bar_after(central.layout(), self.plot_widget, cursors.strip)
        self.graph_look.changed.connect(self._info_cursor_traces_changed)
        # Read again when the profile changes (also from empty, when the
        # cursor watches no trace).
        curve = getattr(self, "curve", None)
        if curve is not None:
            curve.sigPlotChanged.connect(self._info_cursor_traces_changed)
        return cursors.cursors["A"]

    def _info_cursor_traces_changed(self) -> None:
        """Profiles appended, removed, shown or hidden: the cursor's list
        of traces again."""
        cursor = getattr(self, "_info_cursor", None)
        if cursor is not None:
            cursor.schedule_refresh()

    def _info_cursor_curves(self) -> list[GraphCurve]:
        """What is in the graph for its cursors, hidden and empty curves too:
        the profile, Compare's curve, the added ones and then others, such as
        an imaginary part. They are called as in the legend, an own one by
        its dataset."""
        found: list[GraphCurve] = []
        called, beside = self.graph_look.called(), self.right_axis.view

        def add(item, name: str, unlike=None, label: str = "") -> None:
            x, _y = item.getOriginalDataset()
            empty = x is None or not len(x)
            own_x = None
            if unlike:  # two energies, or two units
                energies = unlike[0].endswith(" energy")
                shown_unit = label_parts(self._shown_x_label())[1]
                own_x = (unlike[0], shown_unit) if energies else (label_parts(label)[0] or "x", unlike[0])
            missing = "Curve empty" if empty else "" if item.isVisible() else "Curve hidden"
            view = beside if item in beside.addedItems else None
            found.append(GraphCurve(item, called.get(id(item), ("", ""))[1] or name, missing, view, own_x))

        name = str(getattr(self, "_source_name", "") or getattr(self, "_profile_name", "") or "profile")
        if (own := getattr(self, "curve", None)) is not None:
            add(own, name)
        if callable(getattr(self, "comparison_enabled", None)) and self.comparison_enabled():
            unlike = (self._profile_graph_comparison_entry() or {}).get("unlike")
            add(self.comparison_curve, self._comparison_label, unlike)
        for entry in self._dropped_profiles:
            add(entry["curve"], str(entry.get("name", "")) or "profile", entry["unlike"], entry["label"])
        before = {id(curve.item) for curve in found} | {id(getattr(self, "comparison_curve", None))}
        for index, item in enumerate(self.plot_widget.getPlotItem().listDataItems()):
            if not isinstance(item, pg.PlotDataItem) or id(item) in before:
                continue
            x, _y = item.getOriginalDataset()
            if x is not None and len(x) > 2:  # two points: a guide or a mark
                add(item, item.name() or f"trace {index}")
        times = Counter(curve.name for curve in found)
        for curve in found:
            if times[curve.name] > 1 and id(curve.item) in called:
                curve.name = f"{called[id(curve.item)][0]} · {curve.name}"
        return found

    COPY_VALUES_SHORTCUT = "Ctrl+Shift+C"

    def _connect_profile_graph_controls(self) -> None:
        self.curve_menu.aboutToShow.connect(self._rebuild_profile_curve_menu)
        self.btn_style.clicked.connect(lambda _checked=False: self.show_curves_dialog())
        self.curve_drag = CurveDrag(self)
        self.place_note = QLabel()
        set_label_role(self.place_note, "hint")
        self.place_note.setWordWrap(True)
        self.place_note.hide()
        self.centralWidget().layout().addWidget(self.place_note)
        # The numbers as text, to paste into Igor or a spreadsheet: in the
        # graph's right-click menu and by ⇧⌘C (Copy and ⌘C copy the picture).
        keys = QKeySequence(self.COPY_VALUES_SHORTCUT)
        action = QAction("Copy values", self)
        action.setShortcut(keys)
        action.triggered.connect(lambda _checked=False: self.copy_profile_values())
        plot = self.plot_widget.getPlotItem()
        self.graph_look.menu.put("Copy values", action)
        self.graph_look.add_to_menu("Curves…", self.show_curves_dialog)
        self._curve_menu = self._make_curve_menu()
        for box in (plot.ctrl.fftCheck, plot.ctrl.derivativeCheck, plot.ctrl.phasemapCheck):
            box.toggled.connect(self._plot_option_toggled)
        self.graph_look.begin()
        self._refresh_profile_legend()
        self._copy_values_shortcut = QShortcut(keys, self)
        self._copy_values_shortcut.activated.connect(self.copy_profile_values)
        native = keys.toString(QKeySequence.SequenceFormat.NativeText)
        self.btn_copy_figure.setToolTip(
            f"{self.btn_copy_figure.toolTip()}\n{native} copies the values as text"
        )

    def _plot_option_toggled(self, _checked: bool = False) -> None:
        """What Measure says is of what the graph draws now."""
        if self._scale_kind is not None:
            self._refresh_measurement_outputs()

    def profile_values_text(self) -> str:
        """The curves as tab-separated text, as the axes count them: a
        column of x and one of y for the profile and for each curve added
        to the graph, under their names."""
        x, y, extra = self._operation_profile_data()
        plot = self.plot_widget.getPlotItem()
        scales = [float(getattr(axis := plot.getAxis(name), "data_scale", axis.scale)) for name in ("bottom", "left")]
        labels = [str(plot.getAxis(name).labelText or default) for name, default in (("bottom", "x"), ("left", "y"))]
        columns = [(labels[0], np.asarray(x) * scales[0]), (labels[1], np.asarray(y) * scales[1])]
        # A complex profile shown as Real + imaginary draws two curves.
        imaginary = getattr(self, "curve_imaginary", None)
        if imaginary is not None and imaginary.isVisible():
            # The values: getData() gives the points drawn, their log10 on a
            # log axis.
            _x, values = imaginary.getOriginalDataset()
            if values is not None:
                columns.append((f"{labels[1]} (imaginary)", np.asarray(values) * scales[1]))
        given = {id(entry["x"]): entry["given_x"] for entry in self._dropped_profiles if entry["by_numbers"]}
        for name, other_x, other_y, *unlike in extra:
            if unlike:  # not on this graph's axis: its own numbers and unit
                columns.append((f"{name} x ({unlike[0][0]})", np.asarray(given.get(id(other_x), other_x))))
            elif id(other_x) in given:
                columns.append((f"{name} {labels[0]}", given[id(other_x)]))
            else:
                columns.append((f"{name} {labels[0]}", np.asarray(other_x) * scales[0]))
            columns.append((str(name), np.asarray(other_y) * scales[1]))
        rows = ["\t".join(name.replace("\t", " ") for name, _values in columns)]
        for index in range(max((values.size for _name, values in columns), default=0)):
            rows.append(
                "\t".join(repr(float(values[index])) if index < values.size else "" for _name, values in columns)
            )
        return "\n".join(rows) + "\n"

    def copy_profile_values(self) -> bool:
        x, _y, _extra = self._operation_profile_data()
        if np.size(x) == 0:
            return False
        QApplication.clipboard().setText(self.profile_values_text())
        say_in_window(self, f"Copied {np.size(x)} points as text.", 4000)
        return True

    def _profile_graph_default_color_for_target(self, target_id: str) -> str:
        """A curve's own color, whatever Style made of it."""
        if target_id == "main":
            return str(getattr(self, "_annotation_color", "#000000") or "#000000")
        if target_id == "comparison":
            return "#1976d2"
        if target_id.startswith("dropped:"):
            try:
                index = int(target_id.split(":", 1)[1])
            except (IndexError, TypeError, ValueError):
                return "#000000"
            if 0 <= index < len(self._dropped_profiles):
                return str(self._dropped_profiles[index].get("own_color", "#000000"))
        return "#000000"

    def _profile_graph_default_style_for_target(
        self,
        target_id: str,
    ) -> ProfileCurveStyle:
        default_color = self._profile_graph_default_color_for_target(target_id)
        style = load_profile_curve_style(default_color=default_color)
        if target_id != "main":
            style = style.with_color(default_color)
        return style

    def _profile_graph_style_for_target(
        self,
        target_id: str,
    ) -> ProfileCurveStyle:
        target_id = str(target_id)
        if target_id.startswith("dropped:"):
            try:
                index = int(target_id.split(":", 1)[1])
            except (IndexError, TypeError, ValueError):
                return self._profile_graph_default_style_for_target(target_id)
            if not 0 <= index < len(self._dropped_profiles):
                return self._profile_graph_default_style_for_target(target_id)
            entry = self._dropped_profiles[index]
            style = entry.get("style")
            if not isinstance(style, ProfileCurveStyle):
                style = self._profile_graph_default_style_for_target(target_id)
                entry["style"] = style
            return style
        if target_id not in self._profile_curve_styles:
            self._profile_curve_styles[target_id] = (
                self._profile_graph_default_style_for_target(target_id)
            )
        return self._profile_curve_styles[target_id]

    def _profile_graph_curve_for_target(self, target_id: str):
        if target_id == "main":
            return getattr(self, "curve", None)
        if target_id == "comparison":
            return getattr(self, "comparison_curve", None)
        if target_id.startswith("dropped:"):
            try:
                index = int(target_id.split(":", 1)[1])
            except (IndexError, TypeError, ValueError):
                return None
            if 0 <= index < len(self._dropped_profiles):
                return self._dropped_profiles[index].get("curve")
        return None

    def _profile_graph_apply_target_style(self, target_id: str) -> None:
        curve = self._profile_graph_curve_for_target(str(target_id))
        if curve is None:
            return
        apply_profile_curve_style(
            curve,
            self._profile_graph_style_for_target(str(target_id)),
        )
        curve.set_errors_given(self._errors_of(str(target_id)))

    def refresh_look(self) -> None:
        """The curves again: a black one is drawn in the text colour of the
        current appearance (light or dark)."""
        for target in self._profile_graph_style_targets():
            self._profile_graph_apply_target_style(target["id"])

    def _profile_graph_set_target_style(
        self,
        target_id: str,
        style: ProfileCurveStyle,
        *,
        legend: bool = True,
    ) -> None:
        target_id = str(target_id)
        style = style.normalized(
            default_color=self._profile_graph_default_color_for_target(target_id)
        )
        if target_id.startswith("dropped:"):
            try:
                index = int(target_id.split(":", 1)[1])
            except (IndexError, TypeError, ValueError):
                return
            if not 0 <= index < len(self._dropped_profiles):
                return
            self._dropped_profiles[index]["style"] = style
            self._dropped_profiles[index]["color"] = style.color
        else:
            self._profile_curve_styles[target_id] = style
        self._profile_graph_apply_target_style(target_id)
        if legend:
            self._curves_changed()

    def _curves_changed(self) -> None:
        """Some are drawn otherwise now."""
        self._refresh_profile_legend()
        if (trace := getattr(self, "point_trace", None)) is not None:
            trace.update()  # the dot on the curve

    def _profile_graph_set_target_color(
        self,
        target_id: str,
        color: str,
    ) -> None:
        if target_id == "main" and hasattr(self, "_annotation_color"):
            self._annotation_color = str(color)  # its own from now on
        style = self._profile_graph_style_for_target(target_id).with_color(color)
        self._profile_graph_set_target_style(target_id, style)

    def profile_curve_style_state(self, target_id: str = "main") -> dict:
        return self._profile_graph_style_for_target(target_id).to_dict()

    def set_profile_curve_style_state(
        self,
        target_id: str,
        state: dict | None,
        *,
        default_color: str | None = None,
        legend: bool = True,
    ) -> None:
        """``legend`` False: as in :meth:`add_dropped_profile`."""
        target_id = str(target_id)
        style = ProfileCurveStyle.from_dict(
            state,
            default_color=(
                default_color
                if default_color is not None
                else self._profile_graph_default_color_for_target(target_id)
            ),
        )
        self._profile_graph_set_target_style(target_id, style, legend=legend)

    def _profile_graph_style_targets(self) -> list[dict]:
        targets = [
            {
                "id": "main",
                "own_color": self._profile_graph_default_color_for_target("main"),
                "label": "Main profile",
                "style": self._profile_graph_style_for_target("main").to_dict(),
                "default_style": self._profile_graph_default_style_for_target(
                    "main"
                ).to_dict(),
            }
        ]
        if getattr(self, "comparison_curve", None) is not None:
            targets.append(
                {
                    "id": "comparison",
                    "own_color": self._profile_graph_default_color_for_target("comparison"),
                    "label": "Comparison",
                    "style": self._profile_graph_style_for_target(
                        "comparison"
                    ).to_dict(),
                    "default_style": self._profile_graph_default_style_for_target(
                        "comparison"
                    ).to_dict(),
                }
            )
        first = self._first_added_number()
        for index, entry in enumerate(self._dropped_profiles):
            target_id = f"dropped:{index}"
            targets.append(
                {
                    "id": target_id,
                    "own_color": self._profile_graph_default_color_for_target(target_id),
                    "label": f"w{index + first} · {entry['name']}",
                    "style": self._profile_graph_style_for_target(
                        target_id
                    ).to_dict(),
                    "default_style": self._profile_graph_default_style_for_target(
                        target_id
                    ).to_dict(),
                }
            )
        return targets

    # ......................................................... the Curves window
    def curve_targets(self) -> list[str]:
        """The curves in the graph, hidden ones too, in their order: "main",
        "comparison" and "dropped:0" and on."""
        compared = ["comparison"] * (self._profile_graph_comparison_entry() is not None)
        return ["main", *compared, *(f"dropped:{index}" for index in range(len(self._dropped_profiles)))]

    def curve_shown(self, target: str) -> bool:
        if target.startswith("dropped:"):
            return bool(self._dropped_profiles[int(target.partition(":")[2])]["visible"])
        return target not in self._hidden_curves

    def show_curves(self, targets: list[str], shown: bool, *, legend: bool = True) -> None:
        """Curves that are not shown stay in the graph. ``legend`` False: as in
        :meth:`add_dropped_profile`."""
        for target in targets:
            if target.startswith("dropped:"):
                self._dropped_profiles[int(target.partition(":")[2])]["visible"] = bool(shown)
            else:
                (self._hidden_curves.discard if shown else self._hidden_curves.add)(target)
            self._profile_graph_curve_for_target(target).setVisible(bool(shown))
        if legend:
            self._curves_changed()

    # ......................................................... the two y axes
    def axis_of(self, target: str) -> str:
        """"left" or "right": that of Compare's curve is the right one while
        nobody moved it."""
        return self._profile_graph_style_for_target(target).axis or ("right" if target == "comparison" else "left")

    def curves_on(self, axis: str) -> list[str]:
        """The curves on an axis, hidden ones too, in the order of the graph;
        all of them are on "bottom". The first gives the axis its title."""
        return [target for target in self.curve_targets() if axis in ("bottom", self.axis_of(target))]

    def _items_of(self, target: str) -> list[ProfileCurve]:
        """What is drawn for a curve: of a complex one shown as Real + imaginary
        two."""
        imaginary = getattr(self, "curve_imaginary", None) if target == "main" else None
        return [self._profile_graph_curve_for_target(target), *([] if imaginary is None else [imaginary])]

    def curves_shown(self, axis: str) -> list[ProfileCurve]:
        """The curves that are to be seen on an axis, as they are drawn
        (``getData()``)."""
        return [item for target in self.curves_on(axis) for item in self._items_of(target) if item.isVisible()]

    def view_of_curve(self, target: str) -> pg.ViewBox:
        return self.graph_look.view_of(self.axis_of(target))

    def _put_on_axes(self) -> None:
        """Each curve on its axis, an axis for each that has a curve, and the
        title of its first one."""
        if (compared := getattr(self, "comparison_curve", None)) is not None:
            compared.setVisible("comparison" in self.curve_targets() and self.curve_shown("comparison"))
            compared.opts["name"] = self._comparison_name() or None  # (for Export… as CSV)
        order = self.curves_upwards()
        left, right = (
            [item for target in order if self.axis_of(target) == axis for item in self._items_of(target)] for axis in ("left", "right")
        )
        before = self.graph_look.axis_names()
        highest = [max((self._layer_of(target) for target in self.curves_on(axis)), default=0) for axis in ("left", "right")]
        self.right_axis.place(left, right, highest[1] > highest[0])
        self._name_axes()
        for axis in self.graph_look.axis_names():
            if axis not in before:
                self.graph_look.axis_is_back(axis)

    def _own_y_label(self) -> str:
        """That which the window gives the left axis, for its own curve."""
        own = self.plot_widget.getPlotItem().getAxis("left")
        return f"{own.labelText} ({own.labelUnits})" if own.labelUnits else str(own.labelText)

    def _name_axes(self) -> None:
        plot, name = self.plot_widget.getPlotItem(), self._own_y_label()
        for axis in ("left", "right"):
            first = next(iter(self.curves_on(axis)), "main")
            if first == "main":  # its title is that which the window gives the left axis
                title = None if axis == "left" else name
            elif first == "comparison":
                title = self._comparison_name()
            else:
                entry = self._dropped_profiles[int(first.partition(":")[2])]
                title = entry["y_label"] or entry["name"]
            plot.getAxis(axis).set_named(title)

    def extent_shown(self) -> dict[str, list[float]]:
        """From where to where the curves shown reach along each axis, as its
        view counts; without an axis that has none."""
        found = {}
        for axis in self.graph_look.axis_names():
            number = int(axis != "bottom")
            shown = self.curves_shown(axis)
            values = np.concatenate([
                [], *(curve_in_view(curve)[number] for curve in shown), *(curve.errors_reach(number) for curve in shown),
            ])
            if (values := values[np.isfinite(values)]).size:
                found[axis] = [float(values.min()), float(values.max())]
        return found

    def right_axis_state(self) -> dict | None:
        """For the files: nothing while no curve of a dataset is on it, as
        Compare's."""
        if not set(self.curves_on("right")) - {"comparison"}:
            return None
        view = self.right_axis.view
        return {"range": list(view.viewRange()[1]), "inverted": bool(view.yInverted()), "log": self.right_axis.log}

    @staticmethod
    def right_axis_range(state) -> list[float] | None:
        """The range in :meth:`right_axis_state`, as it comes from a file."""
        ends = state.get("range") if isinstance(state, dict) else None
        if not (isinstance(ends, (list, tuple)) and len(ends) == 2 and all(isinstance(end, (int, float)) for end in ends)):
            return None
        low, high = sorted(map(float, ends))
        return [low, high] if math.isfinite(high - low) and high > low else None

    # .................................................. one over the other
    def _layer_of(self, target: str) -> int:
        return self._profile_graph_style_for_target(target).layer

    def curves_upwards(self) -> list[str]:
        """The curves from the lowest to the uppermost."""
        return sorted(self.curve_targets(), key=self._layer_of)

    def put_in_front(self, target: str, front: bool = True) -> None:
        """Over all other curves, or under them."""
        others = [self._layer_of(other) for other in self.curve_targets() if other != target]
        if others:
            layer = max(*others, 0) + 1 if front else min(*others, 0) - 1
            self.set_curve_styles({target: replace(self._profile_graph_style_for_target(target), layer=layer)})

    def move_to_axis(self, targets: list[str], axis: str) -> None:
        self.set_curve_styles({
            target: replace(self._profile_graph_style_for_target(target), axis=axis) for target in targets
        })

    # ................................................... moved with the mouse
    def place_of_curve(self, target: str) -> CurvePlace:
        return self._profile_graph_style_for_target(target).place

    def scales_of_curve(self, target: str) -> tuple[float, float]:
        """What the axes of a curve multiply its x and y by."""
        plot = self.plot_widget.getPlotItem()
        return tuple(float(plot.getAxis(side).scale) for side in ("bottom", self.axis_of(target)))

    def place_curve(self, target: str, place: CurvePlace) -> None:
        self.set_curve_styles({target: replace(self._profile_graph_style_for_target(target), place=place)})

    def curve_was_placed(self, target: str, before: CurvePlace) -> None:
        """⌘Z puts it back, while the curve is in the graph."""
        curve = self._profile_graph_curve_for_target(target)
        if self.place_of_curve(target) == before:
            return

        moved = {
            name: (now, getattr(before, name)) for name, now in asdict(self.place_of_curve(target)).items() if now != getattr(before, name)
        }

        def undo() -> None:
            for one in self.curve_targets():
                if self._profile_graph_curve_for_target(one) is curve:  # (not what was typed since)
                    there = self.place_of_curve(one)
                    self.place_curve(one, replace(there, **{
                        name: was for name, (now, was) in moved.items() if getattr(there, name) == now
                    }))

        self.plot_widget.marquee.push_step("Curve Move", undo)

    def _other_axis(self, target: str) -> str:
        return "left" if self.axis_of(target) == "right" else "right"

    def _menu_of_curve(self, scene_pos) -> QMenu | None:
        """The right-click menu of the curve there."""
        self._clicked_curve = self.curve_at(scene_pos)
        return self._curve_menu.menu if self._clicked_curve else None

    def _make_curve_menu(self) -> OrderedMenu:
        menu, look = OrderedMenu(QMenu(self.plot_widget), OF_CURVE), self.graph_look
        menu.add("Curves…", lambda: self.show_curves_dialog(self._clicked_curve))
        menu.add("Text…", lambda: look.open_text_dialog(look.name_of(self._profile_graph_curve_for_target(self._clicked_curve))))
        menu.add(
            "Move to Right Axis", lambda: self.move_to_axis([self._clicked_curve], self._other_axis(self._clicked_curve)),
            lambda action: action.setText(f"Move to {self._other_axis(self._clicked_curve).capitalize()} Axis"),
        )
        menu.add(
            "Remove Offset", lambda: self.remove_offset(self._clicked_curve),
            lambda action: action.setVisible(self.place_of_curve(self._clicked_curve) != AS_IT_IS),
        )
        others = lambda action: action.setEnabled(len(self.curve_targets()) > 1)  # noqa: E731
        menu.add("Bring to Front", lambda: self.put_in_front(self._clicked_curve), others)
        menu.add("Send to Back", lambda: self.put_in_front(self._clicked_curve, False), others)
        menu.add("Hide", lambda: self.show_curves([self._clicked_curve], False))
        return menu

    def remove_offset(self, target: str) -> None:
        """Back to where its data are: no offset and no multiplier."""
        before = self.place_of_curve(target)
        self.place_curve(target, AS_IT_IS)
        self.curve_was_placed(target, before)

    def clicks_are_taken(self) -> bool:
        """Whether clicks on the graph belong to a tool of the window."""
        return self.graph_look.drawing.is_active() or self.btn_measure_avg.isChecked()

    def begin_curves(self) -> None:
        """The next curve shown here is another one: shown, and where its data
        are."""
        for target in ("main", *(["comparison"] if getattr(self, "comparison_curve", None) is not None else [])):
            self.show_curves([target], True, legend=False)
            style = self._profile_graph_style_for_target(target).at_place_of(ProfileCurveStyle())
            self._profile_graph_set_target_style(target, style, legend=False)
        self._curves_changed()

    def curves_of_graph(self) -> list[CurveOfGraph]:
        """For the Curves window: named as in the legend."""
        called = self.graph_look.called()
        names = {"main": self._profile_graph_main_legend_label(), "comparison": self._comparison_name()}
        names.update((f"dropped:{index}", entry["name"]) for index, entry in enumerate(self._dropped_profiles))
        return [
            CurveOfGraph(
                target, called.get(id(self._profile_graph_curve_for_target(target)), ("", ""))[1] or names[target],
                self._profile_graph_style_for_target(target), self.curve_shown(target), self.scales_of_curve(target),
                self.axis_of(target),
            )
            for target in self.curve_targets()
        ]

    def _comparison_name(self) -> str:
        return str((self._profile_graph_comparison_entry() or {}).get("name", ""))

    def set_curve_styles(self, styles: dict[str, ProfileCurveStyle]) -> None:
        before = [self.axis_of(target) for target in styles]
        for target, style in styles.items():
            self._profile_graph_set_target_style(target, style, legend=False)
        self._curves_changed()
        if before != [self.axis_of(target) for target in styles]:
            for axis in ("left", "right"):  # (the zoom along x stays)
                if self.curves_on(axis):
                    self.graph_look.show_all(axis)

    def usual_curve_style(self, target: str) -> ProfileCurveStyle:
        """The look of a new curve, at the place that this one has."""
        now, usual = self._profile_graph_style_for_target(target), self._profile_graph_default_style_for_target(target)
        return usual.at_place_of(now)

    def own_curve_color(self, target: str) -> str:
        return self._profile_graph_default_color_for_target(target)

    def show_curves_dialog(self, target: str = "") -> None:
        """For a curve, or those it was open for."""
        if self.curves_dialog is None:
            self.curves_dialog = CurvesDialog(self)
        self.curves_dialog.open_for(target)

    # ......................................................... error bars
    def find_errors_in(self, experiment: Callable) -> None:
        """``experiment()``: that which has the datasets with errors."""
        self._experiment = experiment

    def errors_from(self) -> set[str]:
        """The datasets that give error bars of the graph."""
        return {
            item_id
            for target in self.curve_targets()
            for errors in self._profile_graph_style_for_target(target).error_bars.along().values()
            for item_id in errors.used()
        }

    def _errors_of(self, target: str) -> dict[str, tuple]:
        """The values of the datasets with the errors of a curve, by the axis:
        of the minus and the plus errors, None for one that is not there."""
        bars = self._profile_graph_style_for_target(target).error_bars
        return {
            axis: tuple(self._error_values(item_id, axis, target) for item_id in errors.datasets())
            for axis, errors in bars.along().items() if errors.kind == "dataset"
        }

    def _error_values(self, item_id: str, axis: str, target: str) -> np.ndarray | None:
        """Errors as the curve counts its x or y: in meV for a curve in eV they
        are converted, without a unit they are in that of the curve."""
        item = self._experiment().get(item_id) if item_id and self._experiment is not None else None
        if item is None or not item.is_line_profile or np.iscomplexobj(item.profile.values):
            return None
        values, unit = np.asarray(item.profile.values, dtype=np.float64), attrs_unit(item.profile.attrs)
        entry = self._dropped_profiles[int(target.partition(":")[2])] if target.startswith("dropped:") else {}
        if axis == "y":
            converted = in_units(values, unit, self._unit_of_errors(axis, target))
            return values if converted is None else converted
        calibrated = not unit and entry.get("calibrated", False)
        if entry.get("by_numbers"):
            return self._x_by_numbers(values)
        converted = self._x_on_own_axis(values, unit or entry.get("unit") or self.own_x_unit(), calibrated)
        return values if converted is None else converted

    def error_datasets(self, target: str) -> list[tuple[str, str]]:
        """The 1D datasets that can be errors of a curve, with its number of
        points: id and name."""
        if self._experiment is None:
            return []
        experiment, points = self._experiment(), self.points_of(target)
        items = [
            item for item in experiment.items()
            if item.is_line_profile and item.profile.size == points and not np.iscomplexobj(item.profile.values)
        ]
        return [(item.item_id, name) for item, name in zip(items, experiment.list_names(items))]

    def points_of(self, target: str) -> int:
        x, _y = self._profile_graph_curve_for_target(target).getOriginalDataset()
        return 0 if x is None else len(x)

    def errors_follow(self) -> None:
        """A dataset changed, came or is gone."""
        if not self.errors_from():
            return
        for target in self.curve_targets():
            self._profile_graph_curve_for_target(target).set_errors_given(self._errors_of(target))
        self.say_where_curves_are()
        if self.curves_dialog is not None and self.curves_dialog.isVisible():
            self.curves_dialog.refill()

    def errors_to_tell(self) -> list[str]:
        """What is odd about the error bars of the curves shown."""
        return [why for curve in self.curves_of_graph() if curve.shown and (why := self._odd_errors(curve))]

    def _odd_errors(self, curve: CurveOfGraph) -> str:
        """Why errors that were chosen are not drawn, or may not be those of
        the points they are drawn at."""
        given, points = self._errors_of(curve.target), self.points_of(curve.target)
        odd = ""
        for axis, errors in curve.style.error_bars.along().items():
            for item_id, values in zip(errors.datasets(), given.get(axis, ())):
                if item_id and (values is None or len(values) != points):
                    why = "is no longer here" if values is None else "has another number of points"
                    return f"error bars of {curve.name} are not drawn: their dataset {why}"
                if item_id:
                    odd = odd or self._odd_dataset(curve, axis, item_id)
        return odd

    def _odd_dataset(self, curve: CurveOfGraph, axis: str, item_id: str) -> str:
        profile = self._experiment().get(item_id).profile
        unit, wanted = attrs_unit(profile.attrs), self._unit_of_errors(axis, curve.target)
        if unit and wanted and in_units(1.0, unit, wanted) is None:
            return f"error bars of {curve.name} are drawn as they are: their dataset is in {unit}, the curve in {wanted}"
        mine = self._profile_graph_curve_for_target(curve.target).getOriginalDataset()[0]
        x = np.asarray(profile.coords[profile.dims[0]].values) if profile.dims[0] in profile.coords else None
        if x is not None and x.dtype.kind in "iuf" and len(x) > 1 and (x[-1] - x[0]) * (mine[-1] - mine[0]) < 0:
            return f"error bars of {curve.name} go by the order of the points, and x of their dataset runs the other way"
        return ""

    def _unit_of_errors(self, axis: str, target: str) -> str:
        """The unit in which a curve takes its errors."""
        entry = self._dropped_profiles[int(target.partition(":")[2])] if target.startswith("dropped:") else {}
        if axis == "y":
            return label_parts(entry["y_label"] if entry else self._own_y_label())[1]
        return "" if entry.get("by_numbers") else self.own_x_unit()

    def say_where_curves_are(self) -> None:
        """A line under the graph while a curve is moved or multiplied, so that
        nobody reads other numbers than the data off the axes, while errors are
        not drawn, and where all curves are hidden."""
        note = getattr(self, "place_note", None)
        if note is None or self.curve_drag.is_moving():
            return  # (the window is being made; the graph must not get smaller under the mouse)
        x_turned = self.plot_widget.getViewBox().xInverted()
        shown = [curve for curve in self.curves_of_graph() if curve.shown]
        placed = [
            (curve.name, place_text(curve.style.place, curve.scales, x_turned, self.view_of_curve(curve.target).yInverted()))
            for curve in shown if curve.style.place != AS_IT_IS
        ]
        said = [f"{why[0].upper()}{why[1:]}." for why in self.errors_to_tell()]
        if not shown and self.points_of("main"):
            said.append("All curves of this graph are hidden: right-click > Curves… > Show.")
        if len(placed) == 1:
            said.append(f"{placed[0][0]} is drawn {placed[0][1]}; cursors on it and exports give its data, Measure the axes.")
        elif placed:
            names = ", ".join(name for name, _text in placed[:3])
            more = f" and {len(placed) - 3} more" if len(placed) > 3 else ""
            said.append(f"{names}{more} are drawn moved or multiplied; cursors on them and exports give their data, Measure the axes.")
        note.setText(" ".join(said))
        note.setVisible(bool(said))

    def _profile_graph_update_extra_labels(self) -> None:
        operations_bar = getattr(self, "operations_bar", None)
        if operations_bar is not None and callable(
            getattr(operations_bar, "set_extra_profile_labels", None)
        ):
            operations_bar.set_extra_profile_labels(
                [entry["name"] for entry in self._dropped_profiles]
            )

    def _profile_graph_comparison_entry(self):
        if not callable(getattr(self, "comparison_enabled", None)):
            return None
        try:
            if not self.comparison_enabled():
                return None
        except RuntimeError:
            return None
        y_values = np.asarray(
            getattr(self, "_comparison_y", np.array([], dtype=np.float64)),
            dtype=np.float64,
        )
        if y_values.size == 0:
            return None
        x_values = np.asarray(
            getattr(self, "_comparison_x", np.array([], dtype=np.float64)),
            dtype=np.float64,
        )
        curve = getattr(self, "comparison_curve", None)
        unlike = getattr(self, "_comparison_unlike", None)
        if getattr(self, "_z_display_scale", None) is not None and x_values.size == self._x.size:
            unlike = None  # layer by layer on the scale set by hand
        return {
            "name": getattr(self, "_comparison_label", "comparison dataset"),
            "x": x_values,
            "y": y_values,
            "curve": curve,
            "unlike": unlike,
            "angle_period": getattr(self, "_comparison_angle_period", None),
        }

    def _first_added_number(self) -> int:
        """The w of the first added curve, as in the legend and in formulas:
        with Compare on, w2 is its curve."""
        return 2 if self._profile_graph_comparison_entry() is None else 3

    def _profile_graph_operation_data(self, x_values, y_values):
        """x and y of w1 and, for w2 and on, (name, x, y); a fourth entry,
        the curve's unit and the graph's, where its x is in another quantity
        than the graph's, so that the two cannot be put together."""
        extra_profiles = []
        comparison = self._profile_graph_comparison_entry()
        for entry in ([] if comparison is None else [comparison]) + self._dropped_profiles:
            x = entry["x"]
            if entry.get("converted"):
                x = on_same_points(x, x_values)
            unlike = entry.get("unlike")
            extra_profiles.append((entry["name"], x, entry["y"], *([unlike] if unlike else [])))
        return x_values, y_values, extra_profiles

    def _own_angle_period(self) -> float | None:
        """The period of this graph's own curve where it holds angles."""
        return recorded_angle_period(getattr(self, "_analysis_metadata", None))

    def _operation_angle_periods(self) -> list[float | None]:
        """For w1, w2 … of _operation_profile_data: the period of a curve of
        angles, None for one of other values."""
        comparison = self._profile_graph_comparison_entry()
        entries = ([] if comparison is None else [comparison]) + self._dropped_profiles
        return [self._own_angle_period(), *(entry.get("angle_period") for entry in entries)]

    def angle_period_of(self, curve) -> float | None:
        """The period of ``curve``, one drawn on this graph, where it holds
        angles."""
        if curve is self.curve:
            return self._own_angle_period()
        return next((entry["angle_period"] for entry in self._dropped_profiles if entry["curve"] is curve), None)

    def metadata_as_shown(self) -> dict | None:
        """The analysis record of the curve, its x axis named as shown."""
        return self._analysis_metadata

    def own_x_unit(self) -> str:
        """The unit of the numbers of this graph's own curve."""
        result = (getattr(self, "_analysis_metadata", None) or {}).get("result") or {}
        for key in ("distance_axis_attrs", "z_axis_attrs", "t_axis_attrs"):
            if key in result:
                return attrs_unit(result[key])
        return axis_unit(getattr(self, "_x_label", "")).strip()

    def _shown_x_unit(self) -> str:
        """The unit its x axis shows."""
        return self.own_x_unit()

    def _shown_x_label(self) -> str:
        """What its x axis is called."""
        return self.plot_widget.getPlotItem().getAxis("bottom").labelText

    def _x_on_own_axis(self, x, unit: str, calibrated: bool):
        """x values of another curve, in ``unit``, as this graph's own curve
        counts them; None where that unit cannot be converted.
        ``calibrated``: in the unit of a scale set by hand."""
        return in_units(x, unit, self.own_x_unit())

    def _x_by_numbers(self, x):
        """x values that cannot be converted, where the axis shows their numbers."""
        return x

    def _place_added_curve(self, entry: dict) -> None:
        unit, x = entry["unit"], entry["given_x"]
        as_own = unit is None or no_unit(unit) and entry.get("taken_as_own", False)
        placed = x if as_own else self._x_on_own_axis(x, unit, entry["calibrated"])
        if placed is None and "by_numbers" not in entry and no_unit(unit) and self._x_by_numbers(x) is x:
            # Added without a unit, it is said to be taken in that of the
            # graph: a scale set by hand later is one of this curve, too.
            entry["taken_as_own"] = True
        shown = self._shown_x_unit()
        # Without a unit on either axis: by the numbers, in calculations too.
        entry["unlike"] = (unit, shown) if placed is None and not (no_unit(unit) or no_unit(shown)) else None
        if entry["unlike"] is None:
            entry["unlike"] = unlike_energies(entry["label"], self._shown_x_label())
        entry["by_numbers"] = placed is None
        entry["x"] = self._x_by_numbers(x) if placed is None else placed
        entry["converted"] = placed is not None and placed is not x and in_units(x, unit, shown) is not x

    def _place_added_curves(self) -> None:
        """This graph's own axis got another unit or scale: the added curves
        go where it has their x values."""
        for entry in self._dropped_profiles:
            was = entry["x"]
            self._place_added_curve(entry)
            if not np.array_equal(entry["x"], was, equal_nan=True):
                entry["curve"].setData(entry["x"], entry["y"])

    def add_dropped_profile(
        self, item_id: str, name: str, x, y, *,
        unit: str | None = None, calibrated: bool = False, label: str = "", legend: bool = True,
        angle_period: float | None = None, mark_color: str = "", y_label: str = "",
    ) -> None:
        """Another curve on this graph. Its x values are in ``unit`` (None:
        in the graph's own) and are drawn, and used in w1/w2, as the graph's
        axis counts them. ``label``: the name of its x axis, ``y_label``
        of its values, for an axis that it is the first on. ``angle_period``: that of a curve of angles. ``mark_color``: that of its mark on the image
        it was saved from, which the curve takes unless the graph has it. ``legend``
        False: others follow, and the caller calls
        :meth:`refresh_added_curves` after the last one (400 curves took two
        minutes with a new legend after each)."""
        place = {
            "given_x": np.asarray(x, dtype=np.float64), "unit": unit, "calibrated": calibrated, "label": label,
        }
        self._place_added_curve(place)
        x_values = place["x"]
        y_values = np.asarray(y, dtype=np.float64)
        original_name = str(name)
        duplicate_count = sum(
            1
            for entry in self._dropped_profiles
            if str(entry.get("original_name", entry["name"])) == original_name
        )
        display_name = (
            original_name
            if duplicate_count == 0
            else f"{original_name} ({duplicate_count + 1})"
        )

        marks = [QColor(mark_color).name()] if QColor.isValidColorName(mark_color) else []
        drawn = ["main"] + ["comparison"] * (self._profile_graph_comparison_entry() is not None)
        color = free_color([*marks, *PROFILE_CURVE_COLORS], [
            *(self._profile_graph_style_for_target(target).color for target in drawn),
            *(entry["color"] for entry in self._dropped_profiles),
        ])
        style = load_profile_curve_style(default_color=color).with_color(color)
        curve = ProfileCurve(pen=pg.mkPen(color, width=2), connect="finite")
        self.plot_widget.addItem(curve)
        self._dropped_profiles.append(
            {
                "item_id": str(item_id),
                "name": display_name,
                "original_name": original_name,
                **place,
                "y": y_values,
                "y_label": str(y_label),
                "angle_period": angle_period,
                "curve": curve,
                "color": color,
                "own_color": color,
                "style": style,
                "visible": True,
            }
        )
        curve.setData(x_values, y_values)  # (Average asks what the curve holds)
        self._profile_graph_apply_target_style(
            f"dropped:{len(self._dropped_profiles) - 1}"
        )
        if legend:
            self.refresh_added_curves()

    def refresh_added_curves(self) -> None:
        """The legend and the lists of curves, after some came or went."""
        self._refresh_profile_legend()
        self._profile_graph_update_extra_labels()

    def update_dropped_profile(
        self, item_id: str, name: str, x, y, *,
        unit: str | None = None, calibrated: bool = False, label: str = "",
        angle_period: float | None = None, y_label: str = "",
    ) -> None:
        """The added curves of one dataset take its values, unit (and name)
        as they are now."""
        x_values = np.asarray(x, dtype=np.float64)
        y_values = np.asarray(y, dtype=np.float64)
        for entry in self._dropped_profiles:
            if entry.get("item_id") != str(item_id):
                continue
            if str(entry.get("original_name", entry["name"])) != str(name):
                entry["name"] = entry["original_name"] = str(name)
            entry.update(
                given_x=x_values, y=y_values, unit=unit, calibrated=calibrated, label=label, angle_period=angle_period,
                y_label=str(y_label),
            )
            self._place_added_curve(entry)
            entry["curve"].setData(entry["x"], y_values)
        self._refresh_profile_legend()
        self._profile_graph_update_extra_labels()

    def remove_dropped_profile(self, index: int, *, legend: bool = True) -> None:
        if not 0 <= int(index) < len(self._dropped_profiles):
            return
        gone, *keys = self._added_curve_keys()[int(index):]
        entry = self._dropped_profiles.pop(int(index))
        # (The same dataset once more: its typed name stays with it.)
        self.graph_look.curves_gone({gone}, [(key, now) for key, now in zip(keys, self._added_curve_keys()[int(index):]) if now != key])
        self._take_out(entry["curve"])
        if legend:  # as in add_dropped_profile
            self.refresh_added_curves()

    def _take_out(self, curve) -> None:
        self.right_axis.take_out(curve)
        self.plot_widget.removeItem(curve)

    def clear_dropped_profiles(self) -> None:
        self.graph_look.curves_gone(self._added_curve_keys())
        for entry in self._dropped_profiles:
            self._take_out(entry["curve"])
        self._dropped_profiles.clear()
        self._refresh_profile_legend()
        self._profile_graph_update_extra_labels()

    def autoscale(self) -> None:
        """All of the curves shown, on both axes, up to the typed ranges."""
        main, right = self.plot_widget, self.right_axis.view
        main.enableAutoRange(x=True, y=True)
        right.enableAutoRange(y=True)
        self._show_whole_curves()
        main.enableAutoRange(x=False, y=False)
        right.enableAutoRange(y=False)
        self.graph_look.put_ranges()

    def _show_whole_curves(self) -> None:
        """The view on all of the profile and the added curves. pyqtgraph cuts
        a curve at a million view heights before it looks how tall it is:
        after a flat profile, one with a value of 1e8 was shown up to 1e6."""
        self.plot_widget.autoRange()  # (of both axes)
        for axis, view in (("right", self.right_axis.view), ("left", self.plot_widget.getViewBox())):
            curves = self.curves_shown(axis)
            if not curves:
                continue
            if curves[0].opts["logMode"][1]:
                continue  # no view of powers of ten is that low
            values = np.concatenate([
                *(curve_in_view(curve)[1] for curve in curves), *(curve.errors_reach(1) for curve in curves),
            ])
            values = values[np.isfinite(values)]
            before = None
            while values.size:
                low, high = view.viewRange()[1]
                height = high - low
                if (low, high) == before or (values.max() <= high + height and values.min() >= low - height):
                    break
                before = (low, high)
                view.autoRange()

    def _profile_graph_main_legend_label(self) -> str:
        return str(getattr(self, "_profile_name", "") or "main line")

    def _added_curve_keys(self, *before: str) -> list[str]:
        return added_curve_keys([str(entry["item_id"]) for entry in self._dropped_profiles], *before)

    def _refresh_profile_legend(self) -> None:
        self._put_on_axes()
        self._info_cursor_traces_changed()
        rows = [(self.curve, "main", f"w1 · {self._profile_graph_main_legend_label()}")]
        comparison = self._profile_graph_comparison_entry()
        if comparison is not None and comparison.get("curve") is not None:
            key = f"comparison:{comparison['name']}"  # (which two datasets can have, in two folders)
            self.graph_look.names_follow({key: getattr(self, "_comparison_item_id", "")})
            rows.append((comparison["curve"], key, f"w2 · {comparison['name']}"))
        first = len(rows) + 1
        for number, (key, entry) in enumerate(zip(self._added_curve_keys(), self._dropped_profiles), start=first):
            if entry.get("visible", True):
                rows.append((entry["curve"], key, f"w{number} · {entry['name']}"))
        several = self._has_profile_legend_entries()
        if several and not self._had_profile_legend_entries:
            self._legend_of_one = self.graph_look.legend_shown
        elif self._had_profile_legend_entries and not several:
            self.graph_look.legend_shown = self._legend_of_one  # not what was chosen for the curves that are gone
        self._had_profile_legend_entries = several
        hidden = [id(self._profile_graph_curve_for_target(target)) for target in self._hidden_curves]
        self.graph_look.show_legend([row for row in rows if id(row[0]) not in hidden])
        self._update_legend_controls()
        self.say_where_curves_are()
        if self.curves_dialog is not None and self.curves_dialog.isVisible():
            self.curves_dialog.refill()

    def _has_profile_legend_entries(self) -> bool:
        return self._profile_graph_comparison_entry() is not None or bool(
            self._dropped_profiles
        )

    def _update_legend_controls(self) -> None:
        self.btn_curve_menu.setEnabled(bool(self._dropped_profiles))

    @property
    def _profile_legend_visible(self) -> bool:
        return self.graph_look.has_legend()

    def _set_profile_legend_visible(self, visible: bool) -> None:
        self.graph_look.set_legend(bool(visible))

    def _set_dropped_profile_color(self, index: int, color: str) -> None:
        if not 0 <= int(index) < len(self._dropped_profiles):
            return
        entry = self._dropped_profiles[int(index)]
        entry["style"] = self._profile_graph_style_for_target(
            f"dropped:{int(index)}"
        ).with_color(str(color))
        entry["color"] = entry["style"].color
        self._profile_graph_apply_target_style(f"dropped:{int(index)}")
        self._refresh_profile_legend()

    def _set_dropped_profile_visible(self, index: int, visible: bool, *, legend: bool = True) -> None:
        if 0 <= int(index) < len(self._dropped_profiles):
            self.show_curves([f"dropped:{int(index)}"], visible, legend=legend)

    def _rebuild_profile_curve_menu(self) -> None:
        self.curve_menu.clear()
        if not self._dropped_profiles:
            return
        first = self._first_added_number()
        for index, entry in enumerate(self._dropped_profiles):
            submenu = self.curve_menu.addMenu(menu_text(f"w{index + first} · {entry['name']}"))
            visible_action = QAction("Visible", submenu)
            visible_action.setCheckable(True)
            visible_action.setChecked(bool(entry.get("visible", True)))
            visible_action.toggled.connect(
                lambda visible, i=index: self._set_dropped_profile_visible(
                    i,
                    visible,
                )
            )
            submenu.addAction(visible_action)

            submenu.addSeparator()
            remove_action = submenu.addAction("Remove")
            remove_action.triggered.connect(
                lambda _checked=False, i=index: self.remove_dropped_profile(i)
            )
