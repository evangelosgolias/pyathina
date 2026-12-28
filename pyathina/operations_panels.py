"""The operations panels: the image operations and 4D data processing
(ProcessingPanel) and the operations on one-dimensional datasets
(OneDOperationsPanel).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pyathina.dataset_drops import accept_dataset_drops
from pyathina.experiment import ExperimentItem
from pyathina.icons import set_icon
from pyathina.layer_places import LayersSeen
from pyathina.plain_text import plain_label
from pyathina.profile_operations import (
    operation_label,
    ProfileOperationsBar,
    SMOOTHING_ALGORITHMS,
)
from pyathina.qt_signals import signals_blocked
from pyathina.set_bar import set_action_button, SetBar
from pyathina.settings import app_settings
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.stxm import (
    I0_SOURCE_LABELS,
    I0_SOURCES,
    is_optical_density,
    layer_text,
    MAP_SOURCE_LABELS,
    MAP_SOURCES,
    stxm_record,
)
from pyathina.stxm_fit import REFERENCE_FIT_KIND
from pyathina.theme import (
    set_button_role,
    set_button_state,
    set_label_role,
    set_themed_style,
)
from pyathina.ui_features import (
    CompactDoubleSpinBox,
    ElidedLabel,
    LeaveOutRow,
    RefreshingComboBox,
    set_spin_box_width,
)


class _ReferenceFrameBox(QSpinBox):
    """Its limit follows the stack in front, and may take the number along:
    that is no number typed (valueChanged), after which the reference frame
    no longer follows the layer shown."""

    def setMaximum(self, maximum: int) -> None:  # noqa: N802 (Qt API)
        with signals_blocked(self):
            super().setMaximum(maximum)


class ProcessingPanel(QWidget):
    command_palette_requested = pyqtSignal()
    show_roi_toggled = pyqtSignal(bool)
    line_roi_toggled = pyqtSignal(bool)
    draw_mode_requested = pyqtSignal(str)
    alignment_roi_toggled = pyqtSignal(bool)
    z_profile_requested = pyqtSignal()
    line_profile_requested = pyqtSignal()
    xps_profile_requested = pyqtSignal()
    line_slice_requested = pyqtSignal()
    alignment_requested = pyqtSignal()
    automatic_alignment_requested = pyqtSignal()
    apply_saved_drift_requested = pyqtSignal()
    restore_requested = pyqtSignal()
    manual_drift_enabled_toggled = pyqtSignal(bool)
    manual_anchor_requested = pyqtSignal()
    manual_drift_image_requested = pyqtSignal()
    manual_cascade_requested = pyqtSignal()
    manual_click_drift_toggled = pyqtSignal(bool)
    linear_drift_requested = pyqtSignal()
    save_global_reference_requested = pyqtSignal()
    show_global_reference_toggled = pyqtSignal(bool)
    global_reference_drift_requested = pyqtSignal()
    calculate_xmcd_requested = pyqtSignal()
    interactive_xmcd_requested = pyqtSignal()
    sum_rules_requested = pyqtSignal()
    xmcd_combinations_requested = pyqtSignal()
    split_stack_xmcd_requested = pyqtSignal()
    random_sample_xmcd_requested = pyqtSignal()
    xmld_fit_requested = pyqtSignal()
    xmld_inspect_requested = pyqtSignal()
    magnetization_map_requested = pyqtSignal()
    domain_segmentation_requested = pyqtSignal()
    domain_polar_plot_requested = pyqtSignal()
    angle_histogram_requested = pyqtSignal()
    # Arrow map: block-averaged arrows of an angle map on the front window.
    arrow_map_requested = pyqtSignal()
    rgb_composite_requested = pyqtSignal()
    overlay_requested = pyqtSignal()
    stitch_requested = pyqtSignal()
    stxm_od_requested = pyqtSignal()
    stxm_map_requested = pyqtSignal()
    stxm_spectrum_requested = pyqtSignal()
    stxm_fit_requested = pyqtSignal()
    combination_metadata_toggled = pyqtSignal(bool)
    average_stack_requested = pyqtSignal()
    average_delete_stack_requested = pyqtSignal()
    flip_stack_requested = pyqtSignal()
    fft_requested = pyqtSignal()
    # The Make/Edit data tab (Igor's Data menu): the operation's key (waves_dialogs).
    waves_operation_requested = pyqtSignal(str)
    # 4D data (Chunks group).
    extract_chunks_requested = pyqtSignal()
    split_chunks_requested = pyqtSignal()
    remove_chunks_requested = pyqtSignal()
    swap_chunks_requested = pyqtSignal()
    average_chunks_requested = pyqtSignal()
    sum_chunks_requested = pyqtSignal()
    t_profile_requested = pyqtSignal()
    tz_map_requested = pyqtSignal()
    combine_chunks_requested = pyqtSignal()
    rotate_axes_requested = pyqtSignal()
    bin_image_requested = pyqtSignal()
    resample_image_requested = pyqtSignal()
    rgb_to_grayscale_requested = pyqtSignal()
    grayscale_to_rgb_requested = pyqtSignal()
    normalize_by_image_requested = pyqtSignal()
    normalize_by_line_requested = pyqtSignal()
    normalize_by_stack_requested = pyqtSignal()
    centre_histogram_requested = pyqtSignal()
    rotate_image_requested = pyqtSignal()
    image_calculation_requested = pyqtSignal()
    interactive_image_calculation_requested = pyqtSignal()
    remove_background_requested = pyqtSignal()
    flatten_background_requested = pyqtSignal()
    filter_image_requested = pyqtSignal()
    threshold_image_requested = pyqtSignal()
    fft_filter_requested = pyqtSignal()
    detect_edges_requested = pyqtSignal()
    insert_images_requested = pyqtSignal()
    append_images_requested = pyqtSignal()
    unpack_to_source_requested = pyqtSignal()
    save_layer_requested = pyqtSignal()
    remove_images_requested = pyqtSignal()
    extract_images_requested = pyqtSignal()
    extract_images_to_folder_requested = pyqtSignal()
    partition_stack_requested = pyqtSignal()
    partition_image_requested = pyqtSignal()
    save_roi_view_requested = pyqtSignal()
    apply_roi_view_requested = pyqtSignal(bool)
    save_image_display_defaults_requested = pyqtSignal()
    # Apply settings: True with Shift held (every visible image window).
    apply_image_display_defaults_requested = pyqtSignal(bool)
    linked_view_requested = pyqtSignal()
    rotate_image_from_metadata_requested = pyqtSignal()
    measure_distance_requested = pyqtSignal()
    measure_angle_requested = pyqtSignal()
    measurement_stopped_requested = pyqtSignal()
    mark_distance_requested = pyqtSignal()
    mark_angle_requested = pyqtSignal()
    edit_measurement_markings_toggled = pyqtSignal(bool)
    clear_measurement_markings_requested = pyqtSignal()
    set_measurement_scale_requested = pyqtSignal()
    reciprocal_measurement_toggled = pyqtSignal(bool)
    inverse_two_pi_toggled = pyqtSignal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._backup_available = False
        self._manual_enabled = False
        self._manual_anchor_set = False
        self._linear_drift_pending = False
        self._global_reference_set = False
        self._global_reference_visible = False
        self._roi_view_saved = False
        self._image_display_defaults_available = False
        self._saved_drift_available = False
        self._linked_view_active = False
        # The dataset the reference frame is for, and the one typed for it.
        self._reference_item_id = ""
        self._typed_reference: int | None = None
        self._reference_seen = LayersSeen()
        self.tabs = QTabWidget()
        content_pages = {
            "profilers": (
                self._build_profilers_tab(),
                "Profilers",
                "Profiler operations apply to the image window most recently brought to the front.",
            ),
            "drift": (
                self._build_drift_tab(),
                "Drift",
                "With Use ROI enabled, the transform is estimated from the rectangular ROI and then applied to the complete stack. An _undo backup is created automatically before correction. Manual mode: place the crosshair on a feature and set the anchor; a global reference can be reused on another image or compatible stack.",
            ),
            "image_processing": (
                self._build_image_operations_tab(),
                "Processing",
                "Layer lists use 0-based entries such as 0,3,5-8. For removal, a single number means how many layers to remove starting at the currently displayed image. Background operations modify the active dataset and retain an _undo backup.",
            ),
            "explore_images": (
                self._build_explore_images_tab(),
                "Explore",
                "Saved views and linked views use calibrated axis coordinates. Linked windows must use matching X and Y units. Press Linked view again while either linked window is active to unlink them.",
            ),
            "xmcd": (
                self._build_xmcd_tab(),
                "Magnetism",
                "Standard XMC(L)D uses two equally shaped image datasets selected in the Data Browser or, when none are selected, the front graph of a two-layer stack (w1 = layer 0, w2 = layer 1); interactive XMCD accepts two equally shaped single images. Combinations and XMLD fitting operate on one selected image stack. Domain segmentation uses the active displayed image. Domain polar plots pair equal-shaped angle and radius datasets pixel by pixel.",
            ),
            "stxm": (
                self._build_stxm_tab(),
                "STXM",
                "Transmission (STXM) stacks: the optical density OD = −ln(I/I₀) with I₀ from an ROI on an empty area, a value or a dataset; element maps OD(on-edge) − OD(pre-edge); the OD spectrum of an ROI; an RGB composite of maps.",
            ),
            "waves": (
                self._build_waves_tab(),
                "Make/Edit data",
                "Igor Pro's Data menu: make, duplicate, join, split, redimension and rename waves (the datasets) or compose an expression. Each dialog shows its Igor command and runs it in athina's Igor console.",
            ),
        }
        self.tab_pages = {
            panel_id: (self._scrollable_page(content), title)
            for panel_id, (content, title, _tooltip) in content_pages.items()
        }
        # The 4D data processing panel has its own window (Window > Panels >
        # 4D Data Processing; FourDProcessingWindow), not a tab. It is built here
        # so that it follows the same active target as the tabs.
        self.four_d_page = self._scrollable_page(self._build_four_d_panel())
        self.four_d_page.setToolTip(
            "Operations on the chunks (t) of the 4D dataset in the front "
            "image window. Chunk lists use 0-based entries such as 0,3,5-8. "
            "Combine stacks → 4D joins the 3D stacks selected in the Data "
            "Browser."
        )
        self.tab_tooltips = {
            panel_id: tooltip
            for panel_id, (_content, _title, tooltip) in content_pages.items()
        }
        # Panels with windows of their own elsewhere (1D and 4D data
        # processing) that can also be tabs here, after these (add_panel_page).
        self.extra_pages: dict[str, tuple[QWidget, str]] = {}
        # The panels shown as tabs here (Preferences > Workspace > Tabs in
        # the Operations window; set_included_panels). The others open on
        # their own from Window > Panels.
        self.included_panels: set[str] = set(self.tab_pages)
        for panel_id, (page, title) in self.tab_pages.items():
            index = self.tabs.addTab(page, title)
            page.setToolTip(self.tab_tooltips.get(panel_id, ""))
            self.tabs.setTabToolTip(index, page.toolTip())
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideRight)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.btn_search_commands = QPushButton(
            "Search commands…   "
            + QKeySequence("Ctrl+K").toString(
                QKeySequence.SequenceFormat.NativeText
            )
        )
        self.btn_search_commands.setToolTip(
            "Find and run any athina command by name"
        )
        set_button_role(self.btn_search_commands, "neutral", padding="3px 10px")
        set_icon(self.btn_search_commands, "search", size=15)
        self.btn_search_commands.clicked.connect(
            self.command_palette_requested
        )
        search_row = QHBoxLayout()
        search_row.setContentsMargins(6, 6, 6, 2)
        search_row.addWidget(self.btn_search_commands, stretch=1)
        layout.addLayout(search_row)
        layout.addWidget(self.tabs)
        self.set_active_target(None, None)
        self.set_roi_view_saved(False)
        self.set_image_display_defaults_available(False)
        self.set_saved_drift_available(False)

    @staticmethod
    def _scrollable_page(content: QWidget) -> QScrollArea:
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setMinimumSize(0, 0)
        page.setToolTip(content.toolTip())
        page.setFrameShape(QScrollArea.Shape.NoFrame)
        page.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        page.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        page.setWidget(content)
        return page

    @staticmethod
    def _compact_action_button(
        button: QPushButton,
        *,
        text: str | None = None,
        tooltip: str | None = None,
        expand: bool = False,
    ) -> QPushButton:
        if text is not None:
            button.setText(text)
        if tooltip is None:
            tooltip = button.toolTip() or button.text()
        button.setToolTip(tooltip)
        button.setProperty("base_tooltip", tooltip)
        button.setMinimumWidth(0)
        button.setSizePolicy(
            (
                QSizePolicy.Policy.Expanding
                if expand
                else QSizePolicy.Policy.Maximum
            ),
            QSizePolicy.Policy.Fixed,
        )
        button.setMaximumWidth(16777215 if expand else 150)
        button.setMinimumHeight(24)
        button.setMaximumHeight(32)
        return button

    def _compact_group(
        self,
        title: str,
        rows: list[tuple[QWidget, ...]],
    ) -> QGroupBox:
        """A titled group of compact buttons, two per row (one alone spans
        the row)."""
        group = QGroupBox(title)
        group_layout = QGridLayout(group)
        group_layout.setContentsMargins(8, 6, 8, 8)
        group_layout.setHorizontalSpacing(8)
        group_layout.setVerticalSpacing(6)
        group_layout.setColumnStretch(0, 1)
        group_layout.setColumnStretch(1, 1)
        for row_widgets in rows:
            row_index = group_layout.rowCount()
            visible_widgets = row_widgets[:2]
            for column, widget in enumerate(visible_widgets):
                if isinstance(widget, QPushButton):
                    self._compact_action_button(widget, expand=True)
                column_span = 2 if len(visible_widgets) == 1 else 1
                group_layout.addWidget(
                    widget,
                    row_index,
                    column,
                    1,
                    column_span,
                )
        return group

    @staticmethod
    def _button_role(button: QPushButton, role: str | None) -> None:
        """Apply a semantic theme role with the panel's compact metrics."""
        set_button_role(button, role, padding="2px 8px")

    @staticmethod
    def _button_state(
        button: QPushButton,
        on: bool,
        *,
        off_role: str | None = "neutral",
    ) -> None:
        """Accent tint when a state is set; neutral otherwise."""
        set_button_state(button, on, off_role=off_role, padding="2px 8px")

    def add_panel_page(
        self, panel_id: str, page: QWidget, title: str, tooltip: str = ""
    ) -> None:
        """A panel with a window of its own that can also be a tab here,
        after the others, when chosen in Preferences (out by default)."""
        self.extra_pages[str(panel_id)] = (page, title)
        self.tab_tooltips[str(panel_id)] = tooltip or page.toolTip()

    def panel_order(self) -> list[str]:
        """Every panel that can be a tab here, in the order of the tabs."""
        return [*self.tab_pages, *self.extra_pages]

    def panel_page(self, panel_id: str) -> QWidget | None:
        entry = self.tab_pages.get(str(panel_id)) or self.extra_pages.get(str(panel_id))
        return entry[0] if entry is not None else None

    def is_tab(self, panel_id: str) -> bool:
        """Whether the panel is one of the tabs here now."""
        page = self.panel_page(panel_id)
        return page is not None and self.tabs.indexOf(page) >= 0

    def set_included_panels(self, panel_ids) -> None:
        """The panels shown as tabs here: the others leave (each still
        opens on its own); the caller attaches those newly included, as only
        it knows whether one is open on its own."""
        self.included_panels = {str(panel_id) for panel_id in panel_ids}
        for panel_id in self.panel_order():
            if panel_id not in self.included_panels:
                self.detach_tab(panel_id)

    def detach_tab(self, panel_id: str) -> QWidget | None:
        page = self.panel_page(panel_id)
        if page is None:
            return None
        index = self.tabs.indexOf(page)
        if index >= 0:
            self.tabs.removeTab(index)
            page.setParent(None)
        return page

    def attach_tab(self, panel_id: str) -> None:
        """Back to its place among the tabs, if it is one of them."""
        key = str(panel_id)
        page = self.panel_page(key)
        if page is None or key not in self.included_panels:
            return
        if self.tabs.indexOf(page) >= 0:
            return
        ordered_ids = self.panel_order()
        target_position = sum(
            self.is_tab(other) for other in ordered_ids[: ordered_ids.index(key)]
        )
        title = (self.tab_pages.get(key) or self.extra_pages[key])[1]
        self.tabs.insertTab(target_position, page, title)
        self.tabs.setTabToolTip(
            target_position,
            self.tab_tooltips.get(key, page.toolTip()),
        )

    def attach_all_tabs(self) -> None:
        for panel_id in self.panel_order():
            self.attach_tab(panel_id)

    def select_tab(self, panel_id: str) -> bool:
        entry = self.tab_pages.get(str(panel_id)) or self.extra_pages.get(str(panel_id))
        if entry is None:
            return False
        page, _title = entry
        index = self.tabs.indexOf(page)
        if index < 0:
            return False
        self.tabs.setCurrentIndex(index)
        return True

    def _build_profilers_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_profile_target = plain_label("Target: no active image window")
        self.lbl_profile_target.setWordWrap(True)
        set_label_role(self.lbl_profile_target, "heading")

        self.chk_profile_roi = QCheckBox("Set Rectangular ROI")
        self.chk_line_roi = QCheckBox("Set Line ROI")
        self.chk_profile_roi.hide()
        self.chk_line_roi.hide()
        draw_group = QGroupBox("ROI Draw")
        draw_layout = QGridLayout(draw_group)
        draw_layout.setContentsMargins(8, 8, 8, 8)
        draw_layout.setHorizontalSpacing(6)
        draw_layout.setVerticalSpacing(6)
        self.draw_button_group = QButtonGroup(self)
        self.draw_button_group.setExclusive(True)
        self.draw_shape_buttons: dict[str, QPushButton] = {}
        for row, modes in enumerate(
            (
                (
                    ("line", "Line"),
                    ("rectangle", "Rectangle"),
                    ("circle", "Circle"),
                ),
                (
                    ("ellipse", "Ellipse"),
                    ("polygon", "Polygon"),
                    ("clear", "Clear"),
                ),
            )
        ):
            for column, (mode, label) in enumerate(modes):
                button = self._compact_action_button(
                    QPushButton(label),
                    tooltip=(
                        "Clear the active drawing selection."
                        if mode == "clear"
                        else f"Draw a {label.lower()} selection."
                    ),
                    expand=True,
                )
                button.setMinimumHeight(26)
                if mode != "clear":
                    button.setCheckable(True)
                    self.draw_button_group.addButton(button)
                setattr(self, f"btn_draw_{mode}", button)
                button.clicked.connect(
                    lambda _checked=False, key=mode: (
                        self._request_draw_mode(key)
                    )
                )
                self.draw_shape_buttons[mode] = button
                draw_layout.addWidget(button, row, column)
        self.cmb_zprofile_stat = QComboBox()
        self.cmb_zprofile_stat.addItem("Mean value", userData="mean")
        self.cmb_zprofile_stat.addItem("Summed ROI intensity", userData="sum")
        self.btn_z_profile = QPushButton("Plot z-profile")
        z_profile_group = QGroupBox("Z-profile")
        z_profile_layout = QVBoxLayout(z_profile_group)
        z_profile_layout.setContentsMargins(8, 8, 8, 8)
        z_profile_layout.setSpacing(6)
        z_profile_layout.addWidget(self.cmb_zprofile_stat)
        z_profile_layout.addWidget(self.btn_z_profile)

        self.btn_line_profile = QPushButton("Plot line profile")
        self.btn_xps_profile = QPushButton("Plot XPS profile")
        self.btn_line_slice = QPushButton("Plot plane profile")
        layout.addWidget(self.lbl_profile_target)
        layout.addSpacing(8)
        layout.addWidget(draw_group)
        layout.addWidget(self.chk_profile_roi)
        layout.addWidget(z_profile_group)
        layout.addSpacing(8)
        layout.addWidget(self.chk_line_roi)
        layout.addWidget(self.btn_line_profile)
        layout.addWidget(self.btn_line_slice)
        layout.addWidget(self.btn_xps_profile)
        layout.addStretch()

        self.chk_profile_roi.toggled.connect(self.show_roi_toggled)
        self.chk_line_roi.toggled.connect(self.line_roi_toggled)
        self.btn_z_profile.clicked.connect(self.z_profile_requested)
        self.btn_line_profile.clicked.connect(self.line_profile_requested)
        self.btn_xps_profile.clicked.connect(self.xps_profile_requested)
        self.btn_line_slice.clicked.connect(self.line_slice_requested)
        return tab

    def select_draw_mode(self, mode: str, *, emit: bool = False) -> None:
        mode_key = str(mode).strip().lower()
        self._set_draw_button_state(mode_key)
        if emit:
            self.draw_mode_requested.emit(mode_key)

    def _set_draw_button_state(self, mode: str | None) -> None:
        mode_key = str(mode or "").strip().lower()
        self.draw_button_group.setExclusive(False)
        try:
            for key, button in self.draw_shape_buttons.items():
                if key == "clear":
                    continue
                selected = key == mode_key
                with signals_blocked(button):
                    button.setChecked(selected)
                self._button_state(button, selected, off_role=None)
        finally:
            self.draw_button_group.setExclusive(True)

    def _request_draw_mode(self, mode: str) -> None:
        mode_key = str(mode).strip().lower()
        if mode_key == "clear":
            self._set_draw_button_state(None)
        else:
            self._set_draw_button_state(mode_key)
        self.draw_mode_requested.emit(str(mode))

    def _build_drift_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_drift_target = plain_label("Target: no active image window")
        self.lbl_drift_target.setWordWrap(True)
        set_label_role(self.lbl_drift_target, "heading")

        automatic_group = QGroupBox("Automatic drift correction")
        automatic_layout = QVBoxLayout(automatic_group)
        method_layout = QVBoxLayout()
        self.radio_registration = QRadioButton("Registration")
        self.radio_registration.setToolTip("Image registration")
        self.radio_feature_registration = QRadioButton("Feature")
        self.radio_feature_registration.setToolTip("Feature registration")
        self.radio_correlation = QRadioButton("Correlation")
        self.radio_phase = QRadioButton("Phase")
        self.radio_phase.setToolTip("Phase correlation")
        self.radio_correlation.setChecked(True)
        self.alignment_method_group = QButtonGroup(self)
        for button in (
            self.radio_registration,
            self.radio_feature_registration,
            self.radio_correlation,
            self.radio_phase,
        ):
            self.alignment_method_group.addButton(button)
        method_row = QHBoxLayout()
        method_row.addWidget(self.radio_registration)
        method_row.addWidget(self.radio_feature_registration)
        method_layout.addLayout(method_row)
        method_row_2 = QHBoxLayout()
        method_row_2.addWidget(self.radio_correlation)
        method_row_2.addWidget(self.radio_phase)
        method_layout.addLayout(method_row_2)

        options_form = QFormLayout()
        self.spin_reference = _ReferenceFrameBox()
        self.spin_reference.setMinimum(0)
        self.spin_upsample = QSpinBox()
        self.spin_upsample.setRange(1, 100)
        self.spin_upsample.setValue(10)
        self.spin_workers = QSpinBox()
        self.spin_workers.setMinimum(1)
        self.spin_auto_roi_count = QSpinBox()
        self.spin_auto_roi_count.setRange(1, 12)
        self.spin_auto_roi_count.setValue(5)
        for spin in (
            self.spin_reference,
            self.spin_upsample,
            self.spin_workers,
            self.spin_auto_roi_count,
        ):
            spin.setMinimumWidth(0)
            set_spin_box_width(spin, 86)
            set_themed_style(spin, "disabled_spinbox")
        self.chk_alignment_roi = QCheckBox("Use ROI")
        self.chk_alignment_roi.setToolTip(
            "Estimate drift from the active image window's rectangular ROI."
        )
        self.chk_cumulative_alignment = QCheckBox("Cumulative")
        self.chk_cumulative_alignment.setToolTip(
            "Estimate each step against the neighboring frame and compose "
            "the transforms back to the reference frame. This helps when "
            "contrast changes gradually across a stack."
        )
        set_label_role(self.chk_cumulative_alignment, "heading")
        self.chk_allow_rotation = QCheckBox("Allow rotation")
        self.chk_allow_scale = QCheckBox("Allow scale")
        self.chk_allow_skew = QCheckBox("Allow skew")
        self.chk_save_drift_metadata = QCheckBox("Save drift metadata")
        self.chk_save_drift_metadata.setToolTip(
            "Save drift corrections in dataset metadata"
        )
        self.chk_save_drift_metadata.setChecked(True)
        self.btn_apply_saved_drift = QPushButton(
            "Apply saved drift correction"
        )
        self.btn_apply_saved_drift.setToolTip(
            "Use the correction matrices stored in the dataset selected in the\n"
            "Data Browser (Window > Data Browser opens it) on the active image\n"
            "stack."
        )
        options_form.addRow("Reference frame", self.spin_reference)
        options_form.addRow("Phase upsample", self.spin_upsample)
        options_form.addRow("Worker threads", self.spin_workers)
        options_form.addRow("Auto ROI count", self.spin_auto_roi_count)

        self.btn_align = QPushButton("Drift correction")
        self._compact_action_button(
            self.btn_align,
            text="Drift",
            tooltip="Drift correction",
            expand=True,
        )
        self._button_role(self.btn_align, "primary")
        self.btn_auto_align = QPushButton("Auto drift correction")
        self._compact_action_button(
            self.btn_auto_align,
            text="Auto drift",
            tooltip=(
                "Find several stable feature-rich ROIs automatically, combine "
                "their drift estimates, and apply the correction to the complete "
                "stack."
            ),
            expand=True,
        )
        self._button_role(self.btn_auto_align, "neutral")
        self.progress_align = QProgressBar()
        self.progress_align.setRange(0, 100)
        self.progress_align.setValue(0)
        self.progress_align.setFormat("Idle")
        automatic_layout.addLayout(method_layout)
        automatic_layout.addSpacing(8)
        automatic_layout.addLayout(options_form)
        alignment_option_row = QHBoxLayout()
        alignment_option_row.addWidget(self.chk_alignment_roi)
        alignment_option_row.addWidget(self.chk_cumulative_alignment)
        automatic_layout.addLayout(alignment_option_row)
        transform_option_row = QHBoxLayout()
        transform_option_row.addWidget(self.chk_allow_rotation)
        transform_option_row.addWidget(self.chk_allow_scale)
        transform_option_row.addWidget(self.chk_allow_skew)
        automatic_layout.addLayout(transform_option_row)
        automatic_layout.addWidget(self.chk_save_drift_metadata)
        self._compact_action_button(
            self.btn_apply_saved_drift,
            text="Apply saved",
            tooltip="Apply saved drift correction",
            expand=True,
        )
        automatic_action_row = QHBoxLayout()
        automatic_action_row.setSpacing(4)
        automatic_action_row.addWidget(self.btn_align)
        automatic_action_row.addWidget(self.btn_auto_align)
        automatic_action_row.addWidget(self.btn_apply_saved_drift)
        automatic_layout.addLayout(automatic_action_row)
        automatic_layout.addWidget(self.progress_align)

        manual_group = QGroupBox("Manual drift correction")
        manual_layout = QVBoxLayout(manual_group)
        self.btn_manual_drift = QPushButton(
            "Enable manual drift correction"
        )
        self._compact_action_button(
            self.btn_manual_drift,
            text="Manual drift",
            tooltip="Enable manual drift correction",
            expand=True,
        )
        self.btn_manual_drift.setCheckable(True)
        self.btn_set_manual_anchor = QPushButton("Set anchor")
        self._compact_action_button(
            self.btn_set_manual_anchor,
            text="Anchor",
            tooltip="Set anchor",
            expand=True,
        )
        self.btn_drift_image = QPushButton("Drift image")
        self._compact_action_button(self.btn_drift_image, expand=True)
        self.btn_cascade_drift = QPushButton("Cascade drift")
        self._compact_action_button(
            self.btn_cascade_drift,
            text="Cascade",
            tooltip="Cascade drift",
            expand=True,
        )
        # One choice for every drift correction (it replaced manual drift's
        # Subpixel correction): sub-pixel shifts, interpolated, or whole
        # pixels, copied, as Igor athina's drift without sub-pixel shifts.
        self.chk_whole_pixels = QCheckBox("Whole pixels (automatic and manual)")
        self.chk_whole_pixels.setToolTip(
            "Move layers by whole pixels: values are copied, never\n"
            "interpolated, so every layer keeps its noise and sharpness\n"
            "(Igor athina's drift without sub-pixel shifts). Automatic and\n"
            "manual corrections and Apply saved round their shifts to the\n"
            "nearest pixel. Rotation, scale and skew need interpolation:\n"
            "off while this is ticked."
        )
        # On the Mac a check box draws its text past its layout rectangle.
        self.chk_whole_pixels.setAttribute(
            Qt.WidgetAttribute.WA_LayoutUsesWidgetRect, True
        )
        self.chk_whole_pixels.setMinimumWidth(
            self.chk_whole_pixels.sizeHint().width()
        )
        self.chk_click_drift = QCheckBox("Click + advance")
        self.chk_click_drift.setToolTip("Click to drift and advance")
        self.btn_linear_drift = QPushButton("Linear Drift correction")
        self._compact_action_button(
            self.btn_linear_drift,
            text="Linear drift",
            tooltip="Linear Drift correction",
            expand=True,
        )
        global_reference_row = QHBoxLayout()
        self.btn_save_global_reference = QPushButton(
            "Save global reference"
        )
        self._compact_action_button(
            self.btn_save_global_reference,
            text="Save ref",
            tooltip="Save global reference",
            expand=True,
        )
        self.btn_show_global_reference = QPushButton(
            "Show global reference"
        )
        self._compact_action_button(
            self.btn_show_global_reference,
            text="Show ref",
            tooltip="Show global reference",
            expand=True,
        )
        self.btn_show_global_reference.setCheckable(True)
        global_reference_row.addWidget(self.btn_save_global_reference)
        global_reference_row.addWidget(self.btn_show_global_reference)
        global_drift_row = QHBoxLayout()
        self.cmb_global_drift_scope = QComboBox()
        self.cmb_global_drift_scope.addItem(
            "Whole stack",
            userData="stack",
        )
        self.cmb_global_drift_scope.addItem(
            "Current image",
            userData="image",
        )
        self.btn_global_reference_drift = QPushButton(
            "Drift wrt global reference"
        )
        self._compact_action_button(
            self.btn_global_reference_drift,
            text="Drift to ref",
            tooltip="Drift wrt global reference",
            expand=True,
        )
        global_drift_row.addWidget(self.cmb_global_drift_scope)
        global_drift_row.addWidget(self.btn_global_reference_drift)
        manual_mode_row = QHBoxLayout()
        manual_mode_row.setSpacing(6)
        manual_mode_row.addWidget(self.btn_manual_drift)
        manual_mode_row.addWidget(self.btn_set_manual_anchor)
        manual_layout.addLayout(manual_mode_row)
        self.lbl_manual_hint = QLabel(self.MANUAL_HINT)
        self.lbl_manual_hint.setWordWrap(True)
        set_label_role(self.lbl_manual_hint, "hint")
        manual_layout.addWidget(self.lbl_manual_hint)
        # Tools that only work while manual drift is on stay hidden until
        # then, so the panel shows what can be done now.
        self.manual_tools = QWidget()
        manual_tools_layout = QVBoxLayout(self.manual_tools)
        manual_tools_layout.setContentsMargins(0, 0, 0, 0)
        manual_apply_row = QHBoxLayout()
        manual_apply_row.setSpacing(6)
        manual_apply_row.addWidget(self.btn_drift_image)
        manual_apply_row.addWidget(self.btn_cascade_drift)
        manual_tools_layout.addLayout(manual_apply_row)
        manual_tools_layout.addWidget(self.chk_click_drift)
        manual_tools_layout.addWidget(self.btn_linear_drift)
        manual_tools_layout.addLayout(global_reference_row)
        manual_tools_layout.addLayout(global_drift_row)
        manual_layout.addWidget(self.manual_tools)
        self.manual_tools.hide()

        recovery_group = QGroupBox("Backup recovery")
        recovery_layout = QVBoxLayout(recovery_group)
        self.btn_restore = QPushButton("Restore from backup")
        self._compact_action_button(
            self.btn_restore,
            tooltip="Restore from backup",
            expand=True,
        )
        self.btn_restore.setToolTip(
            "Restore the active drift-corrected dataset from its automatic "
            "_undo backup."
        )
        recovery_row = QHBoxLayout()
        recovery_row.addWidget(self.btn_restore, stretch=1)
        recovery_layout.addLayout(recovery_row)

        layout.addWidget(self.lbl_drift_target)
        layout.addSpacing(8)
        layout.addWidget(self.chk_whole_pixels)
        layout.addWidget(automatic_group)
        layout.addWidget(manual_group)
        layout.addWidget(recovery_group)
        layout.addStretch()

        self.radio_registration.toggled.connect(
            self._update_registration_controls
        )
        self.radio_feature_registration.toggled.connect(
            self._update_registration_controls
        )
        self.chk_whole_pixels.toggled.connect(
            self._update_registration_controls
        )
        self.chk_alignment_roi.toggled.connect(
            self.alignment_roi_toggled
        )
        self.spin_reference.valueChanged.connect(self._reference_was_typed)
        self.btn_align.clicked.connect(self.alignment_requested)
        self.btn_auto_align.clicked.connect(
            self.automatic_alignment_requested
        )
        self.btn_apply_saved_drift.clicked.connect(
            self.apply_saved_drift_requested
        )
        self.btn_restore.clicked.connect(self.restore_requested)
        self.btn_manual_drift.toggled.connect(
            self.manual_drift_enabled_toggled
        )
        self.btn_set_manual_anchor.clicked.connect(
            self.manual_anchor_requested
        )
        self.btn_drift_image.clicked.connect(
            self.manual_drift_image_requested
        )
        self.btn_cascade_drift.clicked.connect(
            self.manual_cascade_requested
        )
        self.chk_click_drift.toggled.connect(
            self.manual_click_drift_toggled
        )
        self.btn_linear_drift.clicked.connect(
            self.linear_drift_requested
        )
        self.btn_save_global_reference.clicked.connect(
            self.save_global_reference_requested
        )
        self.btn_show_global_reference.toggled.connect(
            self.show_global_reference_toggled
        )
        self.btn_global_reference_drift.clicked.connect(
            self.global_reference_drift_requested
        )
        self._update_manual_anchor_style()
        self._update_manual_enable_style()
        self._update_registration_controls()
        return tab

    def _build_image_operations_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_operations_target = plain_label(
            "Target: no active image window"
        )
        self.lbl_operations_target.setWordWrap(True)
        set_label_role(self.lbl_operations_target, "heading")
        self.btn_insert_images = QPushButton("Insert before layer")
        self._compact_action_button(
            self.btn_insert_images,
            text="Insert",
            tooltip="Insert before layer",
        )
        self.btn_append_images = QPushButton("Append to stack")
        self._compact_action_button(
            self.btn_append_images,
            text="Append",
            tooltip="Append to stack",
        )
        self.btn_remove_images = QPushButton("Remove")
        self.btn_operations_restore = QPushButton("Restore from backup")
        self._compact_action_button(
            self.btn_operations_restore,
            tooltip="Restore from backup",
            expand=True,
        )
        self.btn_average_stack = QPushButton("Average stack")
        self.btn_average_delete_stack = QPushButton("Avg+del stack")
        self._button_role(self.btn_average_delete_stack, "danger")
        self.btn_flip_stack = QPushButton("Flip stack")
        self.btn_rotate_axes = QPushButton("Rotate axes")
        self.btn_bin_image = QPushButton("Binning")
        self.btn_resample_image = QPushButton("Resampling")
        self.btn_rgb_to_grayscale = QPushButton("RGB → Grayscale")
        self._compact_action_button(
            self.btn_rgb_to_grayscale,
            text="RGB → Gray",
            tooltip="RGB → Grayscale",
        )
        self.btn_grayscale_to_rgb = QPushButton(
            "Grayscale → RGB (false color)"
        )
        self._compact_action_button(
            self.btn_grayscale_to_rgb,
            text="Gray → RGB",
            tooltip="Grayscale → RGB (false color)",
        )
        self.btn_rgb_to_grayscale.setToolTip(
            "Convert a legacy three-layer RGB or four-layer RGBA dataset "
            "to one scientific luminance image. RGB TIFF imports are "
            "converted automatically."
        )
        self.btn_grayscale_to_rgb.setToolTip(
            "Apply a false-color map to the active grayscale display. "
            "The numerical image remains unchanged."
        )
        self.btn_normalize_by_image = QPushButton("Normalise by image")
        self._compact_action_button(
            self.btn_normalize_by_image,
            text="Normalise by image",
            tooltip="Normalise by image",
        )
        # For the commands without a window of their own; off at every start.
        self.leave_out_image = LeaveOutRow("the image you divide by", text="By image: no dark pixels")
        self.btn_normalize_by_line = QPushButton("Normalise by line")
        self._compact_action_button(
            self.btn_normalize_by_line,
            text="Normalise by line",
            tooltip="Normalise by line",
        )
        self.btn_normalize_by_stack = QPushButton("Normalise by stack")
        self._compact_action_button(
            self.btn_normalize_by_stack,
            text="Normalise by stack",
            tooltip=(
                "Divide the active stack by the stack selected in the Data "
                "Browser: layer by layer, by one of its layers, or by the "
                "average of a range of its layers. Makes <name>_norm_stack."
            ),
        )
        self.btn_centre_histogram = QPushButton("Centre histogram")
        self._compact_action_button(
            self.btn_centre_histogram,
            text="Centre histogram",
            tooltip=(
                "Subtract from each layer the centre of a Gaussian fitted to "
                "its histogram, so XMCD/XMLD images are symmetric about "
                "zero. Changes the dataset; Restore from backup undoes it."
            ),
        )
        self.btn_interactive_image_calculation = QPushButton(
            "Interactive calculation"
        )
        self._compact_action_button(
            self.btn_interactive_image_calculation,
            text="Interactive",
            tooltip="Interactive calculation",
        )
        self.btn_image_calculation = QPushButton("Calculate")
        self._compact_action_button(
            self.btn_image_calculation,
            text="Calculate",
            tooltip="Calculate an expression from two selected datasets",
        )
        self.btn_remove_background = QPushButton("Remove background")
        self._compact_action_button(
            self.btn_remove_background,
            text="Background",
            tooltip="Remove background",
        )
        self.btn_flatten_background = QPushButton(
            "Flatten background"
        )
        self._compact_action_button(
            self.btn_flatten_background,
            text="Flatten",
            tooltip="Flatten background",
        )
        self.btn_filter_image = QPushButton("Filter")
        self.btn_threshold_image = QPushButton("Threshold")
        self.btn_fft_filter = QPushButton("FFT filtering")
        self.btn_fft_filter.setToolTip(
            "Open an interactive Fourier-domain mask editor for the "
            "image selected in the Data Browser."
        )
        self.btn_detect_edges = QPushButton("Edge detection")
        self._compact_action_button(
            self.btn_detect_edges,
            text="Edges",
            tooltip="Edge detection",
        )
        self.btn_extract_images = QPushButton("Extract range")
        self.btn_extract_images_to_folder = QPushButton("Extract to folder")
        self.btn_save_layer = QPushButton("Save layer")
        self.btn_unpack_to_source = QPushButton("Unpack to source")
        self.chk_operations_roi = QCheckBox("Set Rectangular ROI")
        self.btn_partition_stack = QPushButton("Partition wave")
        self.btn_partition_stack.setToolTip(
            "Crop every layer to the marquee (or, without a marquee, the "
            "rectangle ROI) into a new image, trimmed to an even number of "
            "rows and columns."
        )
        self.btn_fft = QPushButton("FFT")
        self.btn_fft.setToolTip(
            f"FFT ({native_shortcut_text('Shift+F')}): the magnitude of the Fourier transform of the image, "
            "or of every layer of a stack, as a new dataset <name>_fft; zero "
            "frequency in the centre, axes in 1/(x and y units)."
        )
        self.btn_rotate_image = QPushButton("Rotate image…")
        self.btn_rotate_image.setToolTip(
            "Rotate the image or stack by any angle, with a live preview; "
            "save a rotated copy (<name>_rot) or overwrite the dataset."
        )
        self.btn_partition_image = QPushButton("Partition layer")
        self.btn_partition_image.setToolTip(
            "Like Partition wave, but only the layer shown in the image window."
        )
        compact_group = self._compact_group

        layout.setSpacing(6)
        layout.addWidget(self.lbl_operations_target)
        layout.addWidget(
            compact_group(
                "Stacks",
                [
                    (self.btn_insert_images, self.btn_append_images),
                    (
                        self.btn_extract_images,
                        self.btn_extract_images_to_folder,
                    ),
                    (self.btn_save_layer, self.btn_remove_images),
                    (self.btn_operations_restore,),
                ],
            )
        )
        layout.addWidget(
            compact_group(
                "Stack/image operations",
                [
                    (self.btn_average_stack, self.btn_average_delete_stack),
                    (self.btn_flip_stack, self.btn_rotate_axes),
                    (self.btn_bin_image, self.btn_resample_image),
                    (self.btn_partition_stack, self.btn_partition_image),
                    (self.btn_fft, self.btn_rotate_image),
                    (self.chk_operations_roi,),
                ],
            )
        )
        layout.addWidget(
            compact_group(
                "Unpack",
                [
                    (self.btn_unpack_to_source,),
                ],
            )
        )
        layout.addWidget(
            compact_group(
                "Normalise / calculate",
                [
                    (self.btn_normalize_by_image, self.btn_normalize_by_line),
                    (self.btn_normalize_by_stack, self.btn_centre_histogram),
                    (self.leave_out_image,),
                    (
                        self.btn_image_calculation,
                        self.btn_interactive_image_calculation,
                    ),
                ],
            )
        )
        layout.addWidget(
            compact_group(
                "Background / filters",
                [
                    (self.btn_remove_background, self.btn_flatten_background),
                    (self.btn_filter_image, self.btn_threshold_image),
                    (self.btn_fft_filter, self.btn_detect_edges),
                ],
            )
        )
        layout.addStretch()

        self.btn_average_stack.clicked.connect(self.average_stack_requested)
        self.btn_average_delete_stack.clicked.connect(
            self.average_delete_stack_requested
        )
        self.btn_insert_images.clicked.connect(self.insert_images_requested)
        self.btn_append_images.clicked.connect(self.append_images_requested)
        self.btn_operations_restore.clicked.connect(self.restore_requested)
        self.btn_flip_stack.clicked.connect(self.flip_stack_requested)
        self.btn_fft.clicked.connect(self.fft_requested)
        self.btn_rotate_axes.clicked.connect(self.rotate_axes_requested)
        self.btn_bin_image.clicked.connect(self.bin_image_requested)
        self.btn_resample_image.clicked.connect(
            self.resample_image_requested
        )
        self.btn_rgb_to_grayscale.clicked.connect(
            self.rgb_to_grayscale_requested
        )
        self.btn_grayscale_to_rgb.clicked.connect(
            self.grayscale_to_rgb_requested
        )
        self.btn_image_calculation.clicked.connect(
            self.image_calculation_requested
        )
        self.btn_normalize_by_image.clicked.connect(
            self.normalize_by_image_requested
        )
        self.btn_normalize_by_line.clicked.connect(
            self.normalize_by_line_requested
        )
        self.btn_normalize_by_stack.clicked.connect(
            self.normalize_by_stack_requested
        )
        self.btn_centre_histogram.clicked.connect(
            self.centre_histogram_requested
        )
        self.btn_rotate_image.clicked.connect(self.rotate_image_requested)
        self.btn_interactive_image_calculation.clicked.connect(
            self.interactive_image_calculation_requested
        )
        self.btn_remove_background.clicked.connect(
            self.remove_background_requested
        )
        self.btn_flatten_background.clicked.connect(
            self.flatten_background_requested
        )
        self.btn_filter_image.clicked.connect(self.filter_image_requested)
        self.btn_threshold_image.clicked.connect(
            self.threshold_image_requested
        )
        self.btn_fft_filter.clicked.connect(self.fft_filter_requested)
        self.btn_detect_edges.clicked.connect(self.detect_edges_requested)
        self.btn_remove_images.clicked.connect(self.remove_images_requested)
        self.btn_extract_images.clicked.connect(self.extract_images_requested)
        self.btn_extract_images_to_folder.clicked.connect(
            self.extract_images_to_folder_requested
        )
        self.btn_save_layer.clicked.connect(self.save_layer_requested)
        self.btn_unpack_to_source.clicked.connect(
            self.unpack_to_source_requested
        )
        self.chk_operations_roi.toggled.connect(self.show_roi_toggled)
        self.btn_partition_stack.clicked.connect(
            self.partition_stack_requested
        )
        self.btn_partition_image.clicked.connect(
            self.partition_image_requested
        )
        return tab

    def _build_waves_tab(self) -> QWidget:
        """Igor's Data menu: each button opens its dialog (waves_dialogs)."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(6)
        self.lbl_waves_target = plain_label("Data folder: root:")
        self.lbl_waves_target.setWordWrap(True)
        set_label_role(self.lbl_waves_target, "heading")
        layout.addWidget(self.lbl_waves_target)
        self.waves_buttons: dict[str, QPushButton] = {}

        def buttons(*entries):
            made = []
            for key, text, tip in entries:
                button = QPushButton(text)
                button.setToolTip(tip)
                button.clicked.connect(
                    lambda _checked=False, value=key: self.waves_operation_requested.emit(value)
                )
                self.waves_buttons[key] = button
                made.append(button)
            return [tuple(made[index:index + 2]) for index in range(0, len(made), 2)]

        layout.addWidget(self._compact_group("Create", buttons(
            ("make", "Make…", "New waves (Make): their names, size, number type and values"),
            ("duplicate", "Duplicate…", "A copy of a wave under a new name (Duplicate)"),
            ("concatenate", "Concatenate…", "Join waves into one (Concatenate)"),
            ("split", "Split…", "The columns, layers or chunks of a wave as waves of their own (SplitWave)"),
        )))
        layout.addWidget(self._compact_group("Size and type", buttons(
            ("redimension", "Redimension…", "New size, precision, or real or complex values (Redimension)"),
            ("rotate", "Rotate…", "Shift the values, wrapping around (Rotate)"),
            ("insert_points", "Insert points…", "Insert rows, columns, layers or chunks (InsertPoints)"),
            ("delete_points", "Delete points…", "Delete rows, columns, layers or chunks (DeletePoints)"),
        )))
        layout.addWidget(self._compact_group("Values", buttons(
            ("compose", "Compose expression…", "Set waves or variables from an expression (wave assignment)"),
            ("unwrap", "Unwrap…", "Undo a modulus in 1D waves, such as a phase (Unwrap)"),
            ("scaling", "Change scaling…", "The axes' start, step and units (athina's Set dataset scaling)"),
        )))
        layout.addWidget(self._compact_group("Names", buttons(
            ("rename", "Rename…", "Rename a wave (Rename)"),
            ("kill", "Kill…", "Remove waves (KillWaves)"),
        )))
        layout.addStretch()
        return tab

    def set_waves_target(self, text: str) -> None:
        """What the Make/Edit data tab's dialogs start from: the current data folder
        and the waves selected in the Data Browser."""
        self.lbl_waves_target.setText(text)

    def _build_four_d_panel(self) -> QWidget:
        """The 4D data processing panel: operations on the chunk axis ``t``."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        title = QLabel("4D data processing")
        set_label_role(title, "title")
        self.lbl_four_d_target = plain_label("Target: no active image window")
        self.lbl_four_d_target.setWordWrap(True)
        set_label_role(self.lbl_four_d_target, "heading")
        self.btn_extract_chunks = QPushButton("Extract chunk")
        self.btn_extract_chunks.setToolTip(
            "Copy chunks into a new dataset: one chunk gives a 3D stack, "
            "several a 4D dataset."
        )
        self.btn_split_chunks = QPushButton("Split to folder")
        self.btn_split_chunks.setToolTip(
            "Every chunk as its own 3D stack, in a new folder."
        )
        self.btn_remove_chunks = QPushButton("Remove chunks")
        self.btn_remove_chunks.setToolTip(
            "Remove chunks from the dataset (a backup is kept)."
        )
        self.btn_swap_chunks = QPushButton("Swap z ↔ t")
        self.btn_swap_chunks.setToolTip(
            "Exchange layers and chunks: layer k of chunk n becomes layer n "
            "of chunk k. One layer per chunk gives a 3D stack along t."
        )
        self.btn_average_chunks = QPushButton("Average chunks")
        self.btn_average_chunks.setToolTip(
            "The mean of all chunks, point by point, as a new 3D stack."
        )
        self.btn_sum_chunks = QPushButton("Sum chunks")
        self.btn_sum_chunks.setToolTip(
            "The sum of all chunks, point by point, as a new 3D stack."
        )
        self.btn_t_profile = QPushButton("t profile")
        self.btn_t_profile.setToolTip(
            "Mean (or sum, as for the z profile) of the selected region on "
            "the layer shown, for every chunk."
        )
        self.btn_tz_map = QPushButton("t–z map")
        self.btn_tz_map.setToolTip(
            "Mean (or sum) of the selected region for every layer and "
            "chunk, as an image: x is z, y is t."
        )
        self.btn_combine_chunks = QPushButton("Combine stacks → 4D")
        self.btn_combine_chunks.setToolTip(
            "Join the 3D stacks selected in the Data Browser (one size) into "
            "a 4D dataset, one chunk each, in the order they were selected."
        )
        # Enabled for a 4D dataset in front; Combine uses the Data Browser.
        self.chunk_buttons = (
            self.btn_extract_chunks,
            self.btn_split_chunks,
            self.btn_remove_chunks,
            self.btn_swap_chunks,
            self.btn_average_chunks,
            self.btn_sum_chunks,
            self.btn_t_profile,
            self.btn_tz_map,
        )
        note = QLabel(
            "Other operations work on the chunk shown, or on every chunk "
            "with All chunks in the image window."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")

        layout.setSpacing(6)
        layout.addWidget(title)
        layout.addWidget(self.lbl_four_d_target)
        layout.addWidget(
            self._compact_group(
                "Chunks",
                [
                    (self.btn_extract_chunks, self.btn_split_chunks),
                    (self.btn_remove_chunks, self.btn_swap_chunks),
                ],
            )
        )
        layout.addWidget(
            self._compact_group(
                "Average / sum",
                [(self.btn_average_chunks, self.btn_sum_chunks)],
            )
        )
        layout.addWidget(
            self._compact_group(
                "Profiles along t",
                [(self.btn_t_profile, self.btn_tz_map)],
            )
        )
        layout.addWidget(
            self._compact_group(
                "Make 4D data",
                [(self.btn_combine_chunks,)],
            )
        )
        layout.addStretch()
        layout.addWidget(note)

        for button, signal in (
            (self.btn_extract_chunks, self.extract_chunks_requested),
            (self.btn_split_chunks, self.split_chunks_requested),
            (self.btn_remove_chunks, self.remove_chunks_requested),
            (self.btn_swap_chunks, self.swap_chunks_requested),
            (self.btn_average_chunks, self.average_chunks_requested),
            (self.btn_sum_chunks, self.sum_chunks_requested),
            (self.btn_t_profile, self.t_profile_requested),
            (self.btn_tz_map, self.tz_map_requested),
            (self.btn_combine_chunks, self.combine_chunks_requested),
        ):
            button.clicked.connect(signal)
        return tab

    @staticmethod
    def _four_d_target_text(item: ExperimentItem | None) -> str:
        """The 4D panel's target line: the dataset and the chunk shown."""
        if item is None:
            return "Target: no active image window"
        if not item.is_4d:
            return f"Target: {item.name} (not 4D data)"
        info = getattr(item.stack, "chunk_info", None)
        if info is None:
            return f"Target: {item.name}"
        text = f"Target: {item.name}, {info.text()}"
        value = info.value_text()
        if value:
            text += f" ({info.label} = {value})"
        return text

    def _build_explore_images_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lbl_explore_target = plain_label("Target: no active image window")
        self.lbl_explore_target.setWordWrap(True)
        set_label_role(self.lbl_explore_target, "heading")
        self.btn_save_roi_view = QPushButton("Save view")
        self._compact_action_button(self.btn_save_roi_view, expand=True)
        self.btn_apply_roi_view = QPushButton("Apply view")
        self._compact_action_button(self.btn_apply_roi_view, expand=True)
        self.btn_apply_roi_view.setToolTip(
            "Apply the saved view to the active image window. Hold Shift "
            "to apply it to every visible image window."
        )
        # Grab keeps the display range (H_low, H_high) with its Lock tick,
        # the colormap, 1:1 and Tight of the active window; Apply settings
        # gives them to the active window, whatever image it shows.
        self.btn_save_image_display_defaults = QPushButton(
            "Grab window settings"
        )
        self._compact_action_button(
            self.btn_save_image_display_defaults,
            text="Grab default",
            tooltip=(
                "Grab the active window's display range (H_low, H_high) "
                "with its Lock tick, its colormap, 1:1 and Tight, for Apply "
                "settings. New windows are not changed."
            ),
            expand=True,
        )
        self._button_role(self.btn_save_image_display_defaults, "neutral")
        self.btn_apply_image_display_defaults = QPushButton(
            "Apply window settings"
        )
        self._compact_action_button(
            self.btn_apply_image_display_defaults,
            text="Apply settings",
            tooltip=(
                "Apply the grabbed range and Lock, colormap, 1:1 and Tight "
                "to the active image window. Hold Shift to apply them to "
                "every visible image window."
            ),
            expand=True,
        )
        self.btn_linked_view = QPushButton("Linked view")
        self._compact_action_button(self.btn_linked_view, expand=True)
        self.btn_rotate_image_from_metadata = QPushButton(
            "Rotate image from metadata"
        )
        self._compact_action_button(
            self.btn_rotate_image_from_metadata,
            text="Rotate (meta)",
            tooltip=(
                "Turn the camera's image to the lab: flip its vertical axis, "
                "then turn it by the FoVRot of its metadata (counter-clockwise "
                "as seen). Every layer turns; the X/Y calibration stays."
            ),
            expand=True,
        )
        measurement_group = QGroupBox("Measure")
        measurement_layout = QVBoxLayout(measurement_group)
        measurement_mode_row = QHBoxLayout()
        self.btn_measure_distance = QPushButton("Measure distance")
        self.btn_measure_angle = QPushButton("Measure angle")
        self._compact_action_button(
            self.btn_measure_distance,
            text="Distance",
            tooltip="Measure distance",
            expand=True,
        )
        self._compact_action_button(
            self.btn_measure_angle,
            text="Angle",
            tooltip="Measure angle",
            expand=True,
        )
        for button in (self.btn_measure_distance, self.btn_measure_angle):
            button.setCheckable(True)
            self._button_role(button, "toggle")
        measurement_mode_row.addWidget(self.btn_measure_distance)
        measurement_mode_row.addWidget(self.btn_measure_angle)
        mark_row = QHBoxLayout()
        self.btn_mark_distance = QPushButton("Mark distance")
        self.btn_mark_angle = QPushButton("Mark angle")
        self._compact_action_button(
            self.btn_mark_distance,
            text="Mark dist.",
            tooltip="Mark distance",
            expand=True,
        )
        self._compact_action_button(
            self.btn_mark_angle,
            text="Mark angle",
            tooltip="Mark angle",
            expand=True,
        )
        mark_row.addWidget(self.btn_mark_distance)
        mark_row.addWidget(self.btn_mark_angle)
        edit_row = QHBoxLayout()
        self.btn_edit_measurement_markings = QPushButton("Edit markings")
        self._compact_action_button(
            self.btn_edit_measurement_markings,
            text="Edit",
            tooltip=(
                "Edit markings: opens the drawing tools, where marks move, "
                "relabel (double-click), restyle and delete like drawn "
                f"objects ({native_shortcut_text('Ctrl+Z')} undoes)"
            ),
            expand=True,
        )
        self.btn_edit_measurement_markings.setCheckable(True)
        self._button_role(self.btn_edit_measurement_markings, "toggle")
        self.btn_clear_measurement_markings = QPushButton("Clear markings")
        self._compact_action_button(
            self.btn_clear_measurement_markings,
            text="Clear",
            tooltip="Clear markings",
            expand=True,
        )
        edit_row.addWidget(self.btn_edit_measurement_markings)
        edit_row.addWidget(self.btn_clear_measurement_markings)
        self.btn_set_measurement_scale = QPushButton("Set scale...")
        self._compact_action_button(self.btn_set_measurement_scale, expand=True)
        self.chk_reciprocal_measurement = QCheckBox("Reciprocal space")
        self.chk_inverse_two_pi = QCheckBox("Adjust inverse scale by 2π")
        self.chk_inverse_two_pi.setEnabled(False)
        self._measurement_dependent_controls = (
            self.btn_mark_distance,
            self.btn_mark_angle,
            self.btn_set_measurement_scale,
            self.chk_reciprocal_measurement,
            self.chk_inverse_two_pi,
        )
        self._set_measurement_controls_active(False)
        scale_row = QHBoxLayout()
        scale_row.addWidget(self.btn_set_measurement_scale, stretch=1)
        scale_row.addStretch(1)
        measurement_layout.addLayout(measurement_mode_row)
        measurement_layout.addLayout(mark_row)
        measurement_layout.addLayout(edit_row)
        measurement_layout.addLayout(scale_row)
        measurement_layout.addWidget(self.chk_reciprocal_measurement)
        measurement_layout.addWidget(self.chk_inverse_two_pi)
        self.btn_linked_view.setToolTip(
            "Link the active image window to another displayed window. "
            "Zooming either window synchronizes the physical view, and the "
            "layers go together by their number; hold "
            "Shift while moving the mouse to mark the same axis position."
        )
        view_group = QGroupBox("Views")
        view_layout = QVBoxLayout(view_group)
        view_layout.setContentsMargins(8, 6, 8, 8)
        view_row = QHBoxLayout()
        view_row.addWidget(self.btn_save_roi_view)
        view_row.addWidget(self.btn_apply_roi_view)
        view_layout.addLayout(view_row)
        window_settings_row = QHBoxLayout()
        window_settings_row.addWidget(self.btn_save_image_display_defaults)
        window_settings_row.addWidget(self.btn_apply_image_display_defaults)
        view_layout.addLayout(window_settings_row)

        self.btn_rgb_composite = QPushButton("RGB composite")
        self._compact_action_button(self.btn_rgb_composite, expand=True)
        self.btn_rgb_composite.setToolTip(
            "Three maps of one area (element maps, say) in one image: as red, "
            "green and blue, or as eight overlap classes with their areas. "
            "Starts from the maps selected in the Data Browser."
        )
        self.btn_overlay = QPushButton("Overlay")
        self._compact_action_button(self.btn_overlay, expand=True)
        self.btn_overlay.setToolTip(
            "Two images on each other: fade from one to the other, wipe, blink, "
            "or their difference; and move the second one onto the first. Takes "
            "the first two images selected in the Data Browser, or the image in "
            "front."
        )
        self.btn_stitch = QPushButton("Stitch Images")
        self._compact_action_button(self.btn_stitch, expand=True)
        self.btn_stitch.setToolTip(
            "Images of neighbouring regions as one large map: their places are "
            "found from what they show, or set by hand, and the overlaps are "
            "blended. Select the images in the Data Browser, or a stack whose "
            "layers are the pieces."
        )
        transform_group = QGroupBox("Compare / transform")
        transform_layout = QVBoxLayout(transform_group)
        transform_layout.setContentsMargins(8, 6, 8, 8)
        transform_row = QHBoxLayout()
        transform_row.addWidget(self.btn_linked_view)
        transform_row.addWidget(self.btn_overlay)
        transform_row.addWidget(self.btn_rgb_composite)
        transform_layout.addLayout(transform_row)
        transform_second_row = QHBoxLayout()
        transform_second_row.addWidget(self.btn_stitch)
        transform_second_row.addWidget(self.btn_rotate_image_from_metadata)
        transform_layout.addLayout(transform_second_row)

        layout.setSpacing(6)
        layout.addWidget(self.lbl_explore_target)
        layout.addWidget(view_group)
        layout.addWidget(transform_group)
        layout.addWidget(measurement_group)
        layout.addStretch()
        self.btn_save_roi_view.clicked.connect(
            self.save_roi_view_requested
        )
        self.btn_apply_roi_view.clicked.connect(
            self._apply_roi_view_clicked
        )
        self.btn_save_image_display_defaults.clicked.connect(
            self.save_image_display_defaults_requested
        )
        self.btn_apply_image_display_defaults.clicked.connect(
            self._apply_image_display_defaults_clicked
        )
        self.btn_linked_view.clicked.connect(self.linked_view_requested)
        self.btn_rotate_image_from_metadata.clicked.connect(
            self.rotate_image_from_metadata_requested
        )
        self.btn_overlay.clicked.connect(lambda _checked=False: self.overlay_requested.emit())
        self.btn_stitch.clicked.connect(lambda _checked=False: self.stitch_requested.emit())
        self.btn_rgb_composite.clicked.connect(
            lambda _checked=False: self.rgb_composite_requested.emit()
        )
        self.btn_measure_distance.toggled.connect(
            self._measure_distance_toggled
        )
        self.btn_measure_angle.toggled.connect(
            self._measure_angle_toggled
        )
        self.btn_mark_distance.clicked.connect(
            self.mark_distance_requested
        )
        self.btn_mark_angle.clicked.connect(self.mark_angle_requested)
        self.btn_edit_measurement_markings.toggled.connect(
            self.edit_measurement_markings_toggled
        )
        self.btn_clear_measurement_markings.clicked.connect(
            self.clear_measurement_markings_requested
        )
        self.btn_set_measurement_scale.clicked.connect(
            self.set_measurement_scale_requested
        )
        self.chk_reciprocal_measurement.toggled.connect(
            self._reciprocal_measurement_changed
        )
        self.chk_inverse_two_pi.toggled.connect(
            self.inverse_two_pi_toggled
        )
        self._update_linked_view_style()
        return tab

    def _reciprocal_measurement_changed(self, checked: bool) -> None:
        active = (
            self.btn_measure_distance.isChecked()
            or self.btn_measure_angle.isChecked()
        )
        self.chk_inverse_two_pi.setEnabled(bool(checked) and active)
        self.reciprocal_measurement_toggled.emit(bool(checked))

    def _apply_roi_view_clicked(self) -> None:
        shift = bool(
            QApplication.keyboardModifiers()
            & Qt.KeyboardModifier.ShiftModifier
        )
        self.apply_roi_view_requested.emit(shift)

    def _apply_image_display_defaults_clicked(self) -> None:
        shift = bool(
            QApplication.keyboardModifiers()
            & Qt.KeyboardModifier.ShiftModifier
        )
        self.apply_image_display_defaults_requested.emit(shift)

    def _set_measurement_controls_active(self, active: bool) -> None:
        for widget in self._measurement_dependent_controls:
            widget.setEnabled(bool(active))
        self.chk_inverse_two_pi.setEnabled(
            bool(active) and self.chk_reciprocal_measurement.isChecked()
        )

    def set_measurement_mode_active(self, mode: str | None) -> None:
        """Synchronize measurement buttons without re-emitting commands."""
        distance = str(mode).casefold() == "distance"
        angle = str(mode).casefold() == "angle"
        for button, checked in (
            (self.btn_measure_distance, distance),
            (self.btn_measure_angle, angle),
        ):
            with signals_blocked(button):
                button.setChecked(checked)
        self._set_measurement_controls_active(
            (distance or angle) and self.btn_measure_distance.isEnabled()
        )

    def show_measurement_state(
        self, mode: str | None, reciprocal: bool, two_pi: bool
    ) -> None:
        """What the window in front measures (None: nothing), and how."""
        for box, checked in (
            (self.chk_reciprocal_measurement, reciprocal),
            (self.chk_inverse_two_pi, two_pi),
        ):
            with signals_blocked(box):
                box.setChecked(bool(checked))
        self.set_measurement_mode_active(mode)

    def _measure_distance_toggled(self, enabled: bool) -> None:
        if enabled and self.btn_measure_angle.isChecked():
            self.btn_measure_angle.setChecked(False)
        self._set_measurement_controls_active(enabled)
        if enabled:
            self.measure_distance_requested.emit()
        elif not self.btn_measure_angle.isChecked():
            self.measurement_stopped_requested.emit()

    def _measure_angle_toggled(self, enabled: bool) -> None:
        if enabled and self.btn_measure_distance.isChecked():
            self.btn_measure_distance.setChecked(False)
        self._set_measurement_controls_active(enabled)
        if enabled:
            self.measure_angle_requested.emit()
        elif not self.btn_measure_distance.isChecked():
            self.measurement_stopped_requested.emit()

    def _build_xmcd_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        title = QLabel("Magnetism and ferroelectric domain analysis")
        set_label_role(title, "heading")
        title.setWordWrap(True)
        self.btn_calculate_xmcd = QPushButton("Calculate XMC(L)D")
        self._compact_action_button(
            self.btn_calculate_xmcd,
            text="XMC(L)D",
            tooltip="Calculate XMC(L)D",
        )
        self.btn_interactive_xmcd = QPushButton("Interactive XMCD")
        self._compact_action_button(
            self.btn_interactive_xmcd,
            text="iXMC(L)D",
            tooltip="Interactive XMCD",
        )
        self.btn_xmcd_combinations = QPushButton(
            "XMC(L)D Combinations"
        )
        self._compact_action_button(
            self.btn_xmcd_combinations,
            text="Combinations",
            tooltip="XMC(L)D of all layer pairs (3D result)",
        )
        self.btn_sum_rules = QPushButton("XMCD sum rules")
        self._compact_action_button(
            self.btn_sum_rules,
            text="Sum rules",
            tooltip=(
                "XMCD sum rules: orbital and spin moments from two helicity "
                "spectra (stacks or saved z-profiles)"
            ),
        )
        self.btn_split_stack_xmcd = QPushButton("Split stack XMCD")
        self._compact_action_button(
            self.btn_split_stack_xmcd,
            text="Split stack",
            tooltip="Split stack XMCD",
        )
        self.btn_random_sample_xmcd = QPushButton(
            "XMCD using random sample"
        )
        self._compact_action_button(
            self.btn_random_sample_xmcd,
            text="Random sample",
            tooltip="XMCD using random sample",
        )
        self.btn_fit_xmld = QPushButton("Fit XMLD map")
        self.btn_inspect_xmld = QPushButton("Inspect XMLD fit")
        self.btn_magnetization_map = QPushButton("Magnetization map")
        self._compact_action_button(
            self.btn_magnetization_map,
            tooltip=(
                "Magnetization map: its direction and size in every pixel, from a "
                "stack of XMCD images with the light from three or more directions"
            ),
        )
        self.btn_domain_segmentation = QPushButton("Domain segmentation")
        self._compact_action_button(
            self.btn_domain_segmentation,
            text="Segment",
            tooltip="Domain segmentation",
        )
        self.btn_domain_polar_plot = QPushButton("Make domain polar plot")
        self._compact_action_button(
            self.btn_domain_polar_plot,
            text="Polar plot",
            tooltip="Make domain polar plot",
        )
        self.btn_arrow_map = QPushButton("Arrow map")
        self._compact_action_button(
            self.btn_arrow_map,
            text="Arrow map",
            tooltip=(
                "Arrows of an angle map on the front image window: the circular "
                "mean of each block of N × N pixels, double arrows for 180° "
                "(axes, such as the XMLD angle), arrows for 360°"
            ),
        )
        self.btn_angle_histogram = QPushButton("Angle histogram")
        self._compact_action_button(
            self.btn_angle_histogram,
            text="Angle histogram",
            tooltip=(
                "Pixels per angle of the active image, as a rose plot that "
                "follows its layer, ROI and colors"
            ),
        )
        self.btn_toggle_comb_metadata = QPushButton(
            "Toggle comb meta display"
        )
        self._compact_action_button(
            self.btn_toggle_comb_metadata,
            text="Pair labels",
            tooltip="Show which layer pair each combination image came from",
        )
        self.btn_toggle_comb_metadata.setCheckable(True)
        self._button_role(self.btn_toggle_comb_metadata, "toggle")

        def compact_button_grid(
            title_text: str,
            rows: Sequence[Sequence[QPushButton]],
        ) -> QGroupBox:
            group = QGroupBox(title_text)
            grid = QGridLayout(group)
            grid.setContentsMargins(8, 6, 8, 8)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            for row_index, row_buttons in enumerate(rows):
                for column_index, button in enumerate(row_buttons):
                    self._compact_action_button(button, expand=True)
                    grid.addWidget(button, row_index, column_index)
            return group

        calculation_group = compact_button_grid(
            "Dichroism Calculation",
            (
                (self.btn_calculate_xmcd, self.btn_interactive_xmcd),
                (self.btn_xmcd_combinations, self.btn_toggle_comb_metadata),
                (self.btn_sum_rules,),
            ),
        )
        # For XMC(L)D, Combinations, Split stack and Random sample, and what an
        # interactive window begins with; off at every start.
        self.leave_out_xmcd = LeaveOutRow("w1 + w2")
        calculation_group.layout().addWidget(self.leave_out_xmcd, 3, 0, 1, 2)
        stack_group = compact_button_grid(
            "Stack sampling XMC(L)D",
            (
                (self.btn_split_stack_xmcd, self.btn_random_sample_xmcd),
            ),
        )
        domain_group = compact_button_grid(
            "Domains",
            (
                (self.btn_domain_segmentation, self.btn_domain_polar_plot),
                (self.btn_fit_xmld, self.btn_inspect_xmld),
                (self.btn_angle_histogram, self.btn_arrow_map),
                (self.btn_magnetization_map,),
            ),
        )

        layout.setSpacing(6)
        layout.addWidget(title)
        layout.addWidget(calculation_group)
        layout.addWidget(stack_group)
        layout.addWidget(domain_group)
        layout.addStretch()
        self.btn_calculate_xmcd.clicked.connect(
            self.calculate_xmcd_requested
        )
        self.btn_interactive_xmcd.clicked.connect(
            self.interactive_xmcd_requested
        )
        self.btn_sum_rules.clicked.connect(self.sum_rules_requested)
        self.btn_xmcd_combinations.clicked.connect(
            self.xmcd_combinations_requested
        )
        self.btn_split_stack_xmcd.clicked.connect(
            self.split_stack_xmcd_requested
        )
        self.btn_random_sample_xmcd.clicked.connect(
            self.random_sample_xmcd_requested
        )
        self.btn_fit_xmld.clicked.connect(self.xmld_fit_requested)
        self.btn_inspect_xmld.clicked.connect(self.xmld_inspect_requested)
        self.btn_magnetization_map.clicked.connect(self.magnetization_map_requested)
        self.btn_domain_segmentation.clicked.connect(
            self.domain_segmentation_requested
        )
        self.btn_angle_histogram.clicked.connect(
            self.angle_histogram_requested
        )
        self.btn_arrow_map.clicked.connect(self.arrow_map_requested)
        self.btn_domain_polar_plot.clicked.connect(
            self.domain_polar_plot_requested
        )
        self.btn_toggle_comb_metadata.toggled.connect(
            self.combination_metadata_toggled
        )
        return tab

    def _build_stxm_tab(self) -> QWidget:
        """Transmission (STXM) stacks: optical density, element maps, the OD
        spectrum of an ROI and an RGB composite of maps."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._stxm_item_id = ""
        self._stxm_stack = None
        self._stxm_frame = 0
        self._stxm_layers: dict[str, tuple[int, int, int]] = {}
        self._stxm_seen: dict[str, LayersSeen] = {}
        self._stxm_picked: set[str] = set()  # by hand; else they are the first and the last
        self._stxm_gone: dict[str, str] = {}  # which of the two, until picked again
        self._stxm_from: dict[str, str] = {}  # "From" picked by hand
        # () -> [(name, item_id)]: the datasets that can give I₀.
        self.stxm_dataset_provider: Callable[[], list] | None = None
        self.lbl_stxm_target = plain_label("Target: no active image window")
        self.lbl_stxm_target.setWordWrap(True)
        set_label_role(self.lbl_stxm_target, "heading")

        # Optical density
        self.cmb_stxm_i0 = QComboBox()
        for key in I0_SOURCES:
            self.cmb_stxm_i0.addItem(I0_SOURCE_LABELS[key], key)
        self.cmb_stxm_i0.setToolTip(
            "I₀, the intensity without sample: the mean of an ROI on an empty "
            "area (layer by layer), a value, or a dataset"
        )
        self.lbl_stxm_i0 = QLabel("I₀")
        self.spin_stxm_i0 = CompactDoubleSpinBox(significant_digits=6)
        self.spin_stxm_i0.setRange(1e-12, 1e15)
        self.spin_stxm_i0.setDecimals(12)
        self.spin_stxm_i0.setValue(1.0)
        self.spin_stxm_i0.setKeyboardTracking(False)
        self.spin_stxm_i0.setToolTip("The same I₀ for every pixel and energy")
        self.cmb_stxm_i0_dataset = RefreshingComboBox(self._fill_stxm_datasets)
        accept_dataset_drops(self.cmb_stxm_i0_dataset)
        self.cmb_stxm_i0_dataset.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_stxm_i0_dataset.setMinimumContentsLength(10)
        self.cmb_stxm_i0_dataset.setToolTip(
            "A saved spectrum with one value per energy, an image of the "
            "target's size, or a stack of its shape"
        )
        self.btn_stxm_od = QPushButton("Calculate OD")
        self.btn_stxm_od.setToolTip(
            "OD = −ln(I/I₀) of the target stack, saved as <name>_od"
        )
        self.lbl_stxm_od_hint = QLabel()
        self.lbl_stxm_od_hint.setWordWrap(True)
        set_label_role(self.lbl_stxm_od_hint, "hint")
        od_group = QGroupBox("Optical density")
        od_layout = QGridLayout(od_group)
        od_layout.setContentsMargins(8, 6, 8, 8)
        od_layout.setHorizontalSpacing(8)
        od_layout.setVerticalSpacing(6)
        od_layout.addWidget(QLabel("I₀ from"), 0, 0)
        od_layout.addWidget(self.cmb_stxm_i0, 0, 1)
        od_layout.addWidget(self.lbl_stxm_i0, 1, 0)
        od_layout.addWidget(self.spin_stxm_i0, 1, 1)
        od_layout.addWidget(self.cmb_stxm_i0_dataset, 1, 1)
        od_layout.addWidget(
            self._compact_action_button(self.btn_stxm_od, expand=True), 2, 0, 1, 2
        )
        od_layout.addWidget(self.lbl_stxm_od_hint, 3, 0, 1, 2)
        od_layout.setColumnStretch(1, 1)

        # Element map
        self.cmb_stxm_map_from = QComboBox()
        for key in MAP_SOURCES:
            self.cmb_stxm_map_from.addItem(MAP_SOURCE_LABELS[key], key)
        self.cmb_stxm_map_from.setToolTip(
            "What the target holds. From intensities the map is the OD jump "
            "up to a constant (I₀ changes with energy)."
        )
        self.spin_stxm_pre = QSpinBox()
        self.spin_stxm_on = QSpinBox()
        self.spin_stxm_width = QSpinBox()
        self.spin_stxm_width.setRange(0, 20)
        self.spin_stxm_width.setPrefix("± ")
        self.spin_stxm_width.setSuffix(" layers")
        self.spin_stxm_width.valueChanged.connect(self._stxm_width_suffix)
        self.spin_stxm_width.setToolTip(
            "Average each side over its layer and this many on either side"
        )
        self.lbl_stxm_pre = QLabel()
        self.lbl_stxm_on = QLabel()
        self.btn_stxm_pre_shown = QPushButton("Shown")
        self.btn_stxm_on_shown = QPushButton("Shown")
        for spin in (self.spin_stxm_pre, self.spin_stxm_on):
            spin.setRange(0, 0)
            spin.setKeyboardTracking(False)
            spin.setToolTip("Layer (from 0)")
        for button, side in (
            (self.btn_stxm_pre_shown, "pre-edge"),
            (self.btn_stxm_on_shown, "on-edge"),
        ):
            self._compact_action_button(
                button, tooltip=f"Use the layer the target window shows as the {side}"
            )
        self.btn_stxm_map = QPushButton("Make element map")
        self.btn_stxm_map.setToolTip(
            "OD(on-edge) − OD(pre-edge) of the target, saved as <name>_map"
        )
        map_group = QGroupBox("Element map")
        map_layout = QGridLayout(map_group)
        map_layout.setContentsMargins(8, 6, 8, 8)
        map_layout.setHorizontalSpacing(8)
        map_layout.setVerticalSpacing(6)
        map_layout.addWidget(QLabel("From"), 0, 0)
        map_layout.addWidget(self.cmb_stxm_map_from, 0, 1, 1, 3)
        map_layout.addWidget(QLabel("Pre-edge"), 1, 0)
        map_layout.addWidget(self.spin_stxm_pre, 1, 1)
        map_layout.addWidget(self.lbl_stxm_pre, 1, 2)
        map_layout.addWidget(self.btn_stxm_pre_shown, 1, 3)
        map_layout.addWidget(QLabel("On-edge"), 2, 0)
        map_layout.addWidget(self.spin_stxm_on, 2, 1)
        map_layout.addWidget(self.lbl_stxm_on, 2, 2)
        map_layout.addWidget(self.btn_stxm_on_shown, 2, 3)
        map_layout.addWidget(QLabel("Average"), 3, 0)
        map_layout.addWidget(
            self.spin_stxm_width, 3, 1, 1, 3, Qt.AlignmentFlag.AlignLeft
        )
        map_layout.addWidget(
            self._compact_action_button(self.btn_stxm_map, expand=True), 4, 0, 1, 4
        )
        map_layout.setColumnStretch(2, 1)

        # Reference fit
        self.btn_stxm_fit = QPushButton("Reference fit…")
        self.btn_stxm_fit.setToolTip(
            "Fit known spectra in every pixel of the OD stack: a map of each "
            "(the thickness in nm, or how much), and the residual"
        )
        self.lbl_stxm_fit_hint = QLabel(
            "The thickness of each material in every pixel, from its known "
            "spectrum (as aXis2000's stack fit)."
        )
        self.lbl_stxm_fit_hint.setWordWrap(True)
        set_label_role(self.lbl_stxm_fit_hint, "hint")
        fit_group = self._compact_group("Reference fit", [(self.btn_stxm_fit,)])
        fit_group.layout().addWidget(
            self.lbl_stxm_fit_hint, fit_group.layout().rowCount(), 0, 1, 2
        )

        # Spectra and composites
        self.btn_stxm_spectrum = QPushButton("OD spectrum")
        self.btn_stxm_spectrum.setToolTip(
            "The spectrum of the ROI on the target (Z-profile): the OD "
            "spectrum when the target is an OD stack"
        )
        self.btn_stxm_composite = QPushButton("RGB composite")
        self.btn_stxm_composite.setToolTip(
            "Up to three element maps in one image, and where they overlap; "
            "starts from the maps selected in the Data Browser"
        )
        tools_group = self._compact_group(
            "Spectra and composites",
            [(self.btn_stxm_spectrum, self.btn_stxm_composite)],
        )

        layout.setSpacing(6)
        layout.addWidget(self.lbl_stxm_target)
        layout.addWidget(od_group)
        layout.addWidget(map_group)
        layout.addWidget(fit_group)
        layout.addWidget(tools_group)
        layout.addStretch()

        settings = app_settings()
        source = str(settings.value("stxm/i0_source", "roi"))
        self.cmb_stxm_i0.setCurrentIndex(max(0, self.cmb_stxm_i0.findData(source)))
        try:
            self.spin_stxm_i0.setValue(float(settings.value("stxm/i0_value", 1.0)))
        except (TypeError, ValueError):
            pass
        self.cmb_stxm_i0.currentIndexChanged.connect(self._stxm_i0_source_changed)
        self.spin_stxm_i0.valueChanged.connect(
            lambda value: app_settings().setValue("stxm/i0_value", float(value))
        )
        self.btn_stxm_od.clicked.connect(
            lambda _checked=False: self.stxm_od_requested.emit()
        )
        self.btn_stxm_map.clicked.connect(
            lambda _checked=False: self.stxm_map_requested.emit()
        )
        self.btn_stxm_spectrum.clicked.connect(
            lambda _checked=False: self.stxm_spectrum_requested.emit()
        )
        self.btn_stxm_fit.clicked.connect(
            lambda _checked=False: self.stxm_fit_requested.emit()
        )
        self.btn_stxm_composite.clicked.connect(
            lambda _checked=False: self.rgb_composite_requested.emit()
        )
        self.cmb_stxm_map_from.currentIndexChanged.connect(self._stxm_from_picked)
        for spin in (self.spin_stxm_pre, self.spin_stxm_on, self.spin_stxm_width):
            spin.valueChanged.connect(self._stxm_layers_changed)
        self.btn_stxm_pre_shown.clicked.connect(
            lambda _checked=False: self.spin_stxm_pre.setValue(self._stxm_frame)
        )
        self.btn_stxm_on_shown.clicked.connect(
            lambda _checked=False: self.spin_stxm_on.setValue(self._stxm_frame)
        )
        self._update_stxm_i0_widgets()
        self._update_stxm_target(None, None)
        return tab

    def _fill_stxm_datasets(self) -> None:
        combo = self.cmb_stxm_i0_dataset
        current = str(combo.currentData() or "")
        with signals_blocked(combo):
            combo.clear()
            combo.addItem("(pick a dataset)", "")
            provider = self.stxm_dataset_provider
            for name, item_id in provider() if callable(provider) else []:
                combo.addItem(str(name), str(item_id))
            combo.setCurrentIndex(max(0, combo.findData(current)))

    def refresh_stxm_datasets(self) -> None:
        """The I₀ dataset picked under its name of now; none when it is gone
        or the experiment is another one (the name stayed in the box, and
        Calculate OD asked for a dataset)."""
        if self.stxm_i0_source() == "dataset":
            self._fill_stxm_datasets()

    def stxm_i0_source(self) -> str:
        """Where I₀ comes from: "roi", "value" or "dataset"."""
        return str(self.cmb_stxm_i0.currentData() or "roi")

    def stxm_i0_dataset_id(self) -> str:
        return str(self.cmb_stxm_i0_dataset.currentData() or "")

    def stxm_map_source(self) -> str:
        """What the target holds for an element map: "od" or "intensities"."""
        return str(self.cmb_stxm_map_from.currentData() or "od")

    def stxm_layers(self) -> tuple[int, int, int]:
        """Pre-edge layer, on-edge layer, and ± layers to average."""
        return (
            int(self.spin_stxm_pre.value()),
            int(self.spin_stxm_on.value()),
            int(self.spin_stxm_width.value()),
        )

    def set_stxm_frame(self, index: int) -> None:
        """The layer the target window shows (for the Shown buttons)."""
        self._stxm_frame = max(0, int(index))

    def _stxm_i0_source_changed(self, *_args) -> None:
        app_settings().setValue("stxm/i0_source", self.stxm_i0_source())
        self._update_stxm_i0_widgets()

    def _update_stxm_i0_widgets(self) -> None:
        source = self.stxm_i0_source()
        self.spin_stxm_i0.setVisible(source == "value")
        self.cmb_stxm_i0_dataset.setVisible(source == "dataset")
        self.lbl_stxm_i0.setVisible(source != "roi")
        self.lbl_stxm_i0.setText("I₀" if source == "value" else "Dataset")
        if source == "dataset":
            self._fill_stxm_datasets()
        self.lbl_stxm_od_hint.setText(
            {
                "roi": (
                    "Draw a rectangle on an area without sample (ROI Draw in "
                    "Profilers), or press Calculate OD and draw it then."
                ),
                "value": (
                    "The same I₀ for every pixel and energy: how I₀ changes "
                    "with energy stays in the OD (an empty area or an I₀ "
                    "spectrum takes it out)."
                ),
                "dataset": (
                    "A spectrum with one value per energy, an image of the "
                    "target's size, or a stack of its shape."
                ),
            }[source]
        )

    def _stxm_width_suffix(self, value: int) -> None:
        self.spin_stxm_width.setSuffix(" layer" if int(value) == 1 else " layers")

    def _update_stxm_target(self, item, current_frame) -> None:
        stack = getattr(item, "stack", None) if item is not None else None
        enabled = stack is not None
        self._stxm_stack = stack
        self.refresh_stxm_datasets()
        if current_frame is not None:
            self.set_stxm_frame(current_frame)
        if not enabled:
            self.lbl_stxm_target.setText("Target: no active image window")
            count = 1
        else:
            count = stack.n_images
        item_id = str(item.item_id) if enabled else ""
        another = item_id != self._stxm_item_id
        self._stxm_item_id = item_id
        pre, on, width = self._stxm_layers.get(
            item_id,
            (0, self._stxm_frame if 0 < self._stxm_frame < count else count - 1, 0)
            if another
            else self.stxm_layers(),
        )
        if enabled:
            # They stay on their images when others are removed or turned round.
            seen = self._stxm_seen.setdefault(item_id, LayersSeen())
            (pre, pre_there), (on, on_there) = seen.follow(item, (pre, on))
            if item_id in self._stxm_layers:
                self._stxm_layers[item_id] = (pre, on, width)
            if item_id in self._stxm_picked and not (pre_there and on_there):
                self._stxm_gone[item_id] = " and ".join(
                    name for name, there in (("Pre-edge", pre_there), ("On-edge", on_there)) if not there
                )
            text = f"Target: {item.name}"
            if count > 1:
                text += f" ({count} layers, {layer_text(stack, 0)} – {layer_text(stack, count - 1)})"
            if is_optical_density(stack):
                text += " · OD"
            if item_id in self._stxm_gone:
                text += f" · The layer picked for {self._stxm_gone[item_id]} is gone: pick another"
            self.lbl_stxm_target.setText(text)
        # The same dataset too: its number of layers changes (Append, Remove).
        for spin, value in (
            (self.spin_stxm_pre, pre),
            (self.spin_stxm_on, on),
            (self.spin_stxm_width, width),
        ):
            with signals_blocked(spin):
                if spin is not self.spin_stxm_width:
                    spin.setRange(0, max(0, count - 1))
                spin.setValue(int(value))
        self._stxm_width_suffix(self.spin_stxm_width.value())
        if count > 1:
            # Kept as the boxes show them: back from another window, On-edge
            # had taken the layer shown by itself (that is what Shown is for).
            self._stxm_layers.setdefault(item_id, self.stxm_layers())
        if another and enabled:
            # As picked for this dataset: optical densities that athina did
            # not make were intensities again after another window.
            source = self._stxm_from.get(item_id) or (
                "od" if is_optical_density(stack) else "intensities"
            )
            with signals_blocked(self.cmb_stxm_map_from):
                self.cmb_stxm_map_from.setCurrentIndex(self.cmb_stxm_map_from.findData(source))
        layered = enabled and count > 1
        self.btn_stxm_od.setEnabled(enabled)
        # A stack to fit, or a map of a fit (its references come back).
        record = stxm_record(stack) if enabled else None
        self.btn_stxm_fit.setEnabled(
            layered or (record is not None and record.get("kind") == REFERENCE_FIT_KIND)
        )
        for widget in (
            self.cmb_stxm_map_from,
            self.spin_stxm_pre,
            self.spin_stxm_on,
            self.spin_stxm_width,
            self.btn_stxm_pre_shown,
            self.btn_stxm_on_shown,
            self.btn_stxm_map,
            self.btn_stxm_spectrum,
        ):
            widget.setEnabled(layered)
        self._update_stxm_layer_labels(stack if enabled else None)

    def _update_stxm_layer_labels(self, stack=None) -> None:
        for spin, label in (
            (self.spin_stxm_pre, self.lbl_stxm_pre),
            (self.spin_stxm_on, self.lbl_stxm_on),
        ):
            label.setText(
                layer_text(stack, spin.value())
                if stack is not None and spin.value() < stack.n_images
                else ""
            )

    def _stxm_from_picked(self, *_args) -> None:
        if self._stxm_item_id:
            self._stxm_from[self._stxm_item_id] = self.stxm_map_source()

    def _stxm_layers_changed(self, *_args) -> None:
        if self._stxm_item_id:
            self._stxm_layers[self._stxm_item_id] = self.stxm_layers()
            self._stxm_picked.add(self._stxm_item_id)
            self._stxm_gone.pop(self._stxm_item_id, None)
        self._update_stxm_layer_labels(self._stxm_stack)

    def set_worker_range(self, maximum: int) -> None:
        maximum = max(1, int(maximum))
        self.spin_workers.setRange(1, maximum)
        self.spin_workers.setValue(maximum)

    MANUAL_HINT = (
        "Turn on Manual drift and click matching features. Drift, "
        "cascade, linear-drift and reference tools appear here."
    )
    # An Interactive XMCD window is the target: the tools here are off.
    PREVIEW_DRIFT_HINT = (
        "Interactive XMCD has its own drift: in its window the arrow keys "
        "move w2 by Drift px. The drift tools here work on datasets."
    )

    def set_active_target(
        self,
        item: ExperimentItem | None,
        current_frame: int | None,
        *,
        backup_available: bool = False,
        interactive_preview: bool = False,
        roi_available: bool | None = None,
    ) -> None:
        enabled = item is not None
        self.lbl_manual_hint.setText(
            self.PREVIEW_DRIFT_HINT if enabled and interactive_preview else self.MANUAL_HINT
        )
        self._backup_available = bool(enabled and backup_available)
        self._update_restore_button_style()
        if item is None:
            text = "Target: no active image window"
            frame_max = 0
        else:
            text = f"Target: {item.name}"
            frame_max = max(0, item.stack.n_images - 1)
        self.lbl_profile_target.setText(text)
        self.lbl_drift_target.setText(text)
        self.lbl_operations_target.setText(text)
        self.lbl_four_d_target.setText(self._four_d_target_text(item))
        if item is not None and str(item.item_id) != self._reference_item_id:
            self._reference_item_id = str(item.item_id)
            self._typed_reference = None
        if item is not None:
            [(typed, there)] = self._reference_seen.follow(item, [self._typed_reference or 0])
            if self._typed_reference is not None:
                self._typed_reference = typed if there else None  # it goes with its image
        with signals_blocked(self.spin_reference):
            self.spin_reference.setMaximum(frame_max)
        # One typed for this dataset stays, whatever the layer shown: a drift
        # correction, a backup or a new name put the layer shown in its place.
        reference = current_frame if self._typed_reference is None else self._typed_reference
        if item is not None and reference is not None:
            with signals_blocked(self.spin_reference):
                self.spin_reference.setValue(
                    max(0, min(int(reference), frame_max))
                )
        for widget in (
            *self.draw_shape_buttons.values(),
            self.chk_profile_roi,
            self.chk_line_roi,
            self.cmb_zprofile_stat,
            self.btn_z_profile,
            self.btn_line_profile,
            self.btn_line_slice,
            self.radio_registration,
            self.radio_feature_registration,
            self.radio_correlation,
            self.radio_phase,
            self.spin_reference,
            self.spin_upsample,
            self.spin_workers,
            self.spin_auto_roi_count,
            self.chk_alignment_roi,
            self.chk_cumulative_alignment,
            self.chk_allow_rotation,
            self.chk_allow_scale,
            self.chk_allow_skew,
            self.chk_save_drift_metadata,
            self.btn_align,
            self.btn_auto_align,
            self.btn_manual_drift,
            self.btn_set_manual_anchor,
            self.btn_drift_image,
            self.btn_cascade_drift,
            self.chk_whole_pixels,
            self.chk_click_drift,
            self.btn_linear_drift,
            self.btn_save_global_reference,
            self.btn_show_global_reference,
            self.cmb_global_drift_scope,
            self.btn_global_reference_drift,
            self.btn_average_stack,
            self.btn_average_delete_stack,
            self.btn_insert_images,
            self.btn_append_images,
            self.btn_operations_restore,
            self.btn_flip_stack,
            self.btn_rotate_axes,
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_normalize_by_image,
            self.btn_normalize_by_line,
            self.btn_normalize_by_stack,
            self.btn_centre_histogram,
            self.btn_image_calculation,
            self.btn_interactive_image_calculation,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
            self.btn_threshold_image,
            self.btn_detect_edges,
            self.btn_remove_images,
            self.btn_extract_images,
            self.btn_extract_images_to_folder,
            self.btn_save_layer,
            self.btn_unpack_to_source,
            self.chk_operations_roi,
            self.btn_save_roi_view,
            self.btn_save_image_display_defaults,
            self.btn_linked_view,
            self.btn_rotate_image_from_metadata,
            self.btn_measure_distance,
            self.btn_measure_angle,
            self.btn_mark_distance,
            self.btn_mark_angle,
            self.btn_edit_measurement_markings,
            self.btn_clear_measurement_markings,
            self.btn_set_measurement_scale,
            self.chk_reciprocal_measurement,
            self.btn_partition_stack,
            self.btn_partition_image,
            self.btn_fft,
            self.btn_rotate_image,
            self.chk_cumulative_alignment,
        ):
            widget.setEnabled(enabled)
        self.btn_average_stack.setEnabled(enabled and frame_max > 0)
        self.btn_average_delete_stack.setEnabled(enabled and frame_max > 0)
        self.btn_flip_stack.setEnabled(enabled and frame_max > 0)
        self.btn_rotate_axes.setEnabled(enabled and frame_max > 0)
        is_4d = bool(enabled and item is not None and item.is_4d)
        for button in self.chunk_buttons:
            button.setEnabled(is_4d and not interactive_preview)
        # Uses the Data Browser selection, whatever is in front.
        self.btn_combine_chunks.setEnabled(True)
        self.btn_restore.setEnabled(enabled and self._backup_available)
        self.btn_operations_restore.setEnabled(
            enabled and self._backup_available
        )
        self.btn_apply_roi_view.setEnabled(self._roi_view_saved)
        if roi_available is not None or not enabled:
            with signals_blocked(self.chk_alignment_roi):
                self.chk_alignment_roi.setChecked(bool(enabled and roi_available))
        self.btn_linked_view.setEnabled(enabled)
        self.btn_rotate_image_from_metadata.setEnabled(enabled)
        self.btn_image_calculation.setEnabled(True)
        self.btn_interactive_image_calculation.setEnabled(True)
        if self.btn_interactive_image_calculation.toolTip().startswith(
            "Display an image dataset"
        ):
            self.btn_interactive_image_calculation.setToolTip("")
        self.chk_inverse_two_pi.setEnabled(
            enabled and self.chk_reciprocal_measurement.isChecked()
        )
        target_text = (
            f"Target: {item.name}"
            if enabled and item is not None
            else "Target: no active image window"
        )
        self.lbl_explore_target.setText(target_text)
        self._update_stxm_target(item, current_frame)
        context_widgets = (
            self.btn_z_profile,
            self.btn_line_profile,
            self.btn_line_slice,
            self.btn_align,
            self.btn_auto_align,
            self.btn_average_stack,
            self.btn_average_delete_stack,
            self.btn_flip_stack,
            self.btn_rotate_axes,
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_normalize_by_image,
            self.btn_normalize_by_line,
            self.btn_normalize_by_stack,
            self.btn_centre_histogram,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
            self.btn_threshold_image,
            self.btn_detect_edges,
        )
        if not enabled:
            for widget in context_widgets:
                widget.setToolTip(
                    "Display an image dataset and activate its window first."
                )
        else:
            for widget in context_widgets:
                if widget.toolTip().startswith("Display an image dataset"):
                    widget.setToolTip(
                        str(widget.property("base_tooltip") or "")
                    )
        if enabled and interactive_preview:
            for widget in (
                self.radio_registration,
                self.radio_feature_registration,
                self.radio_correlation,
                self.radio_phase,
                self.spin_reference,
                self.spin_upsample,
                self.spin_workers,
                self.spin_auto_roi_count,
                self.chk_alignment_roi,
                self.chk_cumulative_alignment,
                self.chk_allow_rotation,
                self.chk_allow_scale,
                self.chk_allow_skew,
                self.chk_save_drift_metadata,
                self.btn_align,
                self.btn_auto_align,
                self.btn_manual_drift,
                self.btn_set_manual_anchor,
                self.btn_drift_image,
                self.btn_cascade_drift,
                self.chk_whole_pixels,
                self.chk_click_drift,
                self.btn_linear_drift,
                self.btn_save_global_reference,
                self.btn_show_global_reference,
                self.cmb_global_drift_scope,
                self.btn_global_reference_drift,
                self.btn_average_stack,
                self.btn_average_delete_stack,
                self.btn_insert_images,
                self.btn_append_images,
                self.btn_flip_stack,
                self.btn_rotate_axes,
                self.btn_remove_images,
                self.btn_extract_images,
                self.btn_extract_images_to_folder,
                self.btn_save_layer,
                self.btn_unpack_to_source,
            ):
                widget.setEnabled(False)
        self.set_manual_drift_state(
            enabled=self._manual_enabled and enabled,
            anchor_set=self._manual_anchor_set,
            linear_pending=self._linear_drift_pending,
            click_mode=self.chk_click_drift.isChecked(),
            global_reference_set=self._global_reference_set,
            global_reference_visible=self._global_reference_visible,
        )
        self.set_saved_drift_available(self._saved_drift_available)
        self._update_registration_controls()
        self._set_measurement_controls_active(
            enabled
            and (
                self.btn_measure_distance.isChecked()
                or self.btn_measure_angle.isChecked()
            )
        )

    def _reference_was_typed(self, value: int) -> None:
        self._typed_reference = int(value)

    def set_alignment_running(self, running: bool) -> None:
        """All off while a drift correction runs. At its end set_active_target
        has given back what the target can use: with an Interactive XMCD
        window in front, which has no drift tools, all the others stayed off."""
        if not running:
            return
        self.btn_align.setEnabled(False)
        self.btn_auto_align.setEnabled(False)
        self.btn_apply_saved_drift.setEnabled(False)
        self.btn_restore.setEnabled(False)
        self.btn_operations_restore.setEnabled(False)
        self.btn_manual_drift.setEnabled(False)
        self.chk_whole_pixels.setEnabled(False)
        self.set_manual_drift_state(
            enabled=False,
            anchor_set=self._manual_anchor_set,
            linear_pending=False,
            click_mode=False,
            global_reference_set=self._global_reference_set,
            global_reference_visible=False,
        )
        for widget in (
            self.radio_registration,
            self.radio_feature_registration,
            self.radio_correlation,
            self.radio_phase,
            self.spin_reference,
            self.spin_upsample,
            self.spin_workers,
            self.spin_auto_roi_count,
            self.chk_alignment_roi,
            self.chk_cumulative_alignment,
            self.chk_allow_rotation,
            self.chk_allow_scale,
            self.chk_allow_skew,
            self.chk_save_drift_metadata,
            self.btn_bin_image,
            self.btn_resample_image,
            self.btn_normalize_by_image,
            self.btn_normalize_by_line,
            self.btn_normalize_by_stack,
            self.btn_centre_histogram,
            self.btn_remove_background,
            self.btn_flatten_background,
            self.btn_filter_image,
            self.btn_threshold_image,
            self.btn_detect_edges,
            self.btn_insert_images,
            self.btn_append_images,
            self.btn_remove_images,
            self.btn_extract_images,
            self.btn_extract_images_to_folder,
            self.btn_save_layer,
            self.btn_unpack_to_source,
            self.btn_rotate_axes,
            self.chk_operations_roi,
            self.btn_save_roi_view,
            self.btn_save_image_display_defaults,
            self.btn_linked_view,
            self.btn_rotate_image_from_metadata,
            self.btn_measure_distance,
            self.btn_measure_angle,
            self.btn_mark_distance,
            self.btn_mark_angle,
            self.btn_edit_measurement_markings,
            self.btn_clear_measurement_markings,
            self.btn_set_measurement_scale,
            self.chk_reciprocal_measurement,
            self.btn_partition_stack,
            self.btn_partition_image,
            self.btn_fft,
            self.btn_rotate_image,
            self.btn_average_stack,
            self.btn_average_delete_stack,
            self.btn_flip_stack,
        ):
            widget.setEnabled(False)
        self._update_registration_controls()  # Allow…: only where the method can
        self._set_measurement_controls_active(False)
        self.btn_apply_roi_view.setEnabled(self._roi_view_saved)
        self.progress_align.setValue(0)
        self.progress_align.setFormat("Aligning... %p%")

    def set_manual_drift_state(
        self,
        *,
        enabled: bool,
        anchor_set: bool,
        linear_pending: bool,
        click_mode: bool = False,
        global_reference_set: bool = False,
        global_reference_visible: bool = False,
    ) -> None:
        target_available = self.btn_manual_drift.isEnabled()
        self._manual_enabled = bool(enabled and target_available)
        self._manual_anchor_set = bool(anchor_set)
        self._linear_drift_pending = bool(linear_pending)
        self._global_reference_set = bool(global_reference_set)
        self._global_reference_visible = bool(
            global_reference_visible and self._global_reference_set
        )
        with signals_blocked(self.btn_manual_drift):
            self.btn_manual_drift.setChecked(self._manual_enabled)
        with signals_blocked(self.chk_click_drift):
            self.chk_click_drift.setChecked(
                bool(click_mode and self._manual_enabled and anchor_set)
            )
        self.btn_set_manual_anchor.setEnabled(self._manual_enabled)
        self.manual_tools.setVisible(self._manual_enabled)
        self.lbl_manual_hint.setVisible(not self._manual_enabled)
        self.btn_drift_image.setEnabled(
            self._manual_enabled and self._manual_anchor_set
        )
        self.btn_cascade_drift.setEnabled(
            self._manual_enabled and self._manual_anchor_set
        )
        self.chk_click_drift.setEnabled(
            self._manual_enabled and self._manual_anchor_set
        )
        self.btn_linear_drift.setEnabled(self._manual_enabled)
        self.btn_linear_drift.setText(
            (
                "Set final"
                if self._linear_drift_pending
                else "Linear drift"
            )
        )
        self.btn_linear_drift.setToolTip(
            (
                "Set the final position/layer"
                if self._linear_drift_pending
                else "Linear Drift correction"
            )
        )
        self.btn_save_global_reference.setEnabled(self._manual_enabled)
        global_controls_enabled = (
            self._manual_enabled and self._global_reference_set
        )
        self.btn_show_global_reference.setEnabled(
            global_controls_enabled
        )
        self.cmb_global_drift_scope.setEnabled(global_controls_enabled)
        self.btn_global_reference_drift.setEnabled(
            global_controls_enabled
        )
        with signals_blocked(self.btn_show_global_reference):
            self.btn_show_global_reference.setChecked(
                bool(global_controls_enabled and self._global_reference_visible)
            )
        self._update_manual_anchor_style()
        self._update_manual_enable_style()

    def _update_manual_anchor_style(self) -> None:
        self._button_state(self.btn_set_manual_anchor, self._manual_anchor_set)

    def _update_manual_enable_style(self) -> None:
        self._button_state(self.btn_manual_drift, self._manual_enabled)

    def _update_restore_button_style(self) -> None:
        # Restoring overwrites the current data, so it is a danger action
        # whenever a backup exists to restore from.
        role = "danger" if self._backup_available else "neutral"
        self._button_role(self.btn_restore, role)
        self._button_role(self.btn_operations_restore, role)

    def set_roi_view_saved(self, saved: bool) -> None:
        self._roi_view_saved = bool(saved)
        self._button_state(self.btn_save_roi_view, self._roi_view_saved)
        self.btn_apply_roi_view.setEnabled(self._roi_view_saved)

    def set_image_display_defaults_available(self, available: bool) -> None:
        self._image_display_defaults_available = bool(available)
        self._button_state(
            self.btn_apply_image_display_defaults,
            self._image_display_defaults_available,
        )
        self.btn_apply_image_display_defaults.setEnabled(
            self._image_display_defaults_available
        )

    def set_linked_view_active(self, active: bool) -> None:
        self._linked_view_active = bool(active)
        self._update_linked_view_style()

    def _update_linked_view_style(self) -> None:
        self._button_state(self.btn_linked_view, self._linked_view_active)
        self.btn_linked_view.setText(
            "Unlink view" if self._linked_view_active else "Linked view"
        )

    def set_metadata_rotation_applied(self, applied: bool) -> None:
        if bool(applied):
            self.btn_rotate_image_from_metadata.setText("Undo rotation")
            self._button_state(self.btn_rotate_image_from_metadata, True)
            self.btn_rotate_image_from_metadata.setToolTip(
                "Restore this dataset from the metadata-rotation backup"
            )
            return
        self.btn_rotate_image_from_metadata.setText("Rotate (meta)")
        self._button_role(self.btn_rotate_image_from_metadata, None)
        self.btn_rotate_image_from_metadata.setToolTip(
            str(
                self.btn_rotate_image_from_metadata.property("base_tooltip")
                or "Rotate image from metadata"
            )
        )

    def set_saved_drift_available(self, available: bool) -> None:
        self._saved_drift_available = bool(available)
        self._button_state(
            self.btn_apply_saved_drift,
            self._saved_drift_available,
        )
        self.btn_apply_saved_drift.setEnabled(
            self._saved_drift_available and self.btn_align.isEnabled()
        )

    def global_drift_scope(self) -> str:
        return str(self.cmb_global_drift_scope.currentData())

    def whole_pixels_enabled(self) -> bool:
        """Drift corrections move layers by whole pixels."""
        return self.chk_whole_pixels.isChecked()

    def manual_subpixel_enabled(self) -> bool:
        return not self.whole_pixels_enabled()

    def _update_registration_controls(self) -> None:
        enabled = (
            (
                self.radio_registration.isChecked()
                or self.radio_feature_registration.isChecked()
            )
            and (
                self.radio_registration.isEnabled()
                or self.radio_feature_registration.isEnabled()
            )
            # Rotation, scale and skew need interpolation.
            and not self.chk_whole_pixels.isChecked()
        )
        for checkbox in (
            self.chk_allow_rotation,
            self.chk_allow_scale,
            self.chk_allow_skew,
        ):
            checkbox.setEnabled(enabled)
            # Only the image/feature methods use these options.
            checkbox.setVisible(
                self.radio_registration.isChecked()
                or self.radio_feature_registration.isChecked()
            )


class OneDOperationsPanel(QWidget):
    """Standalone panel for operations on one-dimensional datasets."""

    operation_result_requested = pyqtSignal(
        object,
        str,
        object,
        object,
        str,
        object,
    )
    baseline_requested = pyqtSignal(object, str)
    background_requested = pyqtSignal(object, str)
    peak_fit_requested = pyqtSignal(object, str)
    stitch_requested = pyqtSignal()
    # Sets of spectra: show one of the set (its window becomes the
    # target); make the last operation on every spectrum of the set.
    set_member_requested = pyqtSignal(str)
    set_operation_requested = pyqtSignal(object, object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._target = None
        self._followed_bar = None
        self._profile_type = "line"
        self._target_label_text = "Target: no active 1D profile"
        self._smoothing_labels: dict[QWidget, QLabel] = {}

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        title = QLabel("1D data processing")
        set_label_role(title, "title")
        self.lbl_target = plain_label(self._target_label_text)
        self.lbl_target.setWordWrap(True)
        set_label_role(self.lbl_target, "heading")
        layout.addWidget(title)
        layout.addWidget(self.lbl_target)

        self.set_bar = SetBar(self, compact=True)
        self.btn_set_apply = set_action_button(
            "Apply to all",
            "Make the last operation (Mean = 1, Mean = 0, Region mean or "
            "maximum, Smooth, an expression of w1) on every spectrum of the "
            "set: the results go to a new folder",
        )
        self.lbl_set_operation = ElidedLabel("")
        set_label_role(self.lbl_set_operation, "hint")
        self.set_bar.add_action(self.btn_set_apply)
        self.set_bar.add_action(self.lbl_set_operation, stretch=1)
        layout.addWidget(self.set_bar)

        operations_group = QGroupBox("Operations")
        operations_layout = QVBoxLayout(operations_group)
        operations_layout.setContentsMargins(6, 7, 6, 6)
        operations_layout.setSpacing(4)
        self.operations_bar = ProfileOperationsBar(
            None,
            None,
            self,
            expanded=True,
        )
        self.operations_bar.setEnabled(False)
        self.operations_bar.set_removal_controls_visible(False)
        self.operations_bar.set_smoothing_controls_visible(False)
        operations_layout.addWidget(self.operations_bar)
        self._style_group_box(operations_group)
        layout.addWidget(operations_group)

        smoothing_group = QGroupBox("Smoothing")
        smoothing_layout = QVBoxLayout(smoothing_group)
        smoothing_layout.setContentsMargins(6, 7, 6, 6)
        smoothing_layout.setSpacing(5)
        smoothing_top = QHBoxLayout()
        smoothing_top.setContentsMargins(0, 0, 0, 0)
        smoothing_top.setSpacing(6)
        smoothing_top.addWidget(QLabel("Algorithm"))
        self.cmb_smoothing_algorithm = QComboBox()
        self.cmb_smoothing_algorithm.setMinimumContentsLength(8)
        self.cmb_smoothing_algorithm.setMaximumWidth(170)
        for key, label in SMOOTHING_ALGORITHMS:
            self.cmb_smoothing_algorithm.addItem(label, key)
        smoothing_top.addWidget(self.cmb_smoothing_algorithm)
        self.btn_apply_smoothing = QPushButton("Smooth")
        self._style_round_button(self.btn_apply_smoothing, primary=True)
        self.btn_apply_smoothing.setEnabled(False)
        smoothing_top.addWidget(self.btn_apply_smoothing)
        smoothing_top.addStretch()
        smoothing_layout.addLayout(smoothing_top)

        smoothing_grid = QGridLayout()
        smoothing_grid.setContentsMargins(0, 0, 0, 0)
        smoothing_grid.setHorizontalSpacing(5)
        smoothing_grid.setVerticalSpacing(4)
        self.spin_smoothing_window = QSpinBox()
        self.spin_smoothing_window.setRange(3, 999)
        self.spin_smoothing_window.setSingleStep(2)
        self.spin_smoothing_window.setValue(5)
        set_spin_box_width(self.spin_smoothing_window, 72)
        self.spin_smoothing_passes = QSpinBox()
        self.spin_smoothing_passes.setRange(1, 50)
        self.spin_smoothing_passes.setValue(1)
        set_spin_box_width(self.spin_smoothing_passes, 64)
        self.spin_smoothing_sigma = QDoubleSpinBox()
        self.spin_smoothing_sigma.setRange(0.01, 999.0)
        self.spin_smoothing_sigma.setDecimals(4)
        self.spin_smoothing_sigma.setSingleStep(0.25)
        self.spin_smoothing_sigma.setValue(1.0)
        set_spin_box_width(self.spin_smoothing_sigma, 86)
        self.spin_smoothing_percentile = QDoubleSpinBox()
        self.spin_smoothing_percentile.setRange(0.0, 100.0)
        self.spin_smoothing_percentile.setDecimals(2)
        self.spin_smoothing_percentile.setSingleStep(5.0)
        self.spin_smoothing_percentile.setValue(50.0)
        set_spin_box_width(self.spin_smoothing_percentile, 82)
        self.spin_smoothing_polynomial = QSpinBox()
        self.spin_smoothing_polynomial.setRange(0, 12)
        self.spin_smoothing_polynomial.setValue(2)
        set_spin_box_width(self.spin_smoothing_polynomial, 64)
        self.spin_smoothing_span = QDoubleSpinBox()
        self.spin_smoothing_span.setRange(1.0, 100.0)
        self.spin_smoothing_span.setDecimals(2)
        self.spin_smoothing_span.setSingleStep(2.5)
        self.spin_smoothing_span.setSuffix(" %")
        self.spin_smoothing_span.setValue(15.0)
        set_spin_box_width(self.spin_smoothing_span, 86)
        self.spin_smoothing_robust = QSpinBox()
        self.spin_smoothing_robust.setRange(0, 10)
        self.spin_smoothing_robust.setValue(2)
        set_spin_box_width(self.spin_smoothing_robust, 64)
        self.edit_smoothing_coefficients = QLineEdit("1, 2, 1")
        self.edit_smoothing_coefficients.setMinimumWidth(120)
        self.edit_smoothing_coefficients.setMaximumWidth(180)
        controls = (
            ("Window", self.spin_smoothing_window),
            ("Passes", self.spin_smoothing_passes),
            ("Sigma", self.spin_smoothing_sigma),
            ("Percentile", self.spin_smoothing_percentile),
            ("Polynomial", self.spin_smoothing_polynomial),
            ("Span", self.spin_smoothing_span),
            ("Robust", self.spin_smoothing_robust),
            ("Coeffs", self.edit_smoothing_coefficients),
        )
        for index, (label, widget) in enumerate(controls):
            row = index // 2
            column = 2 * (index % 2)
            self._add_smoothing_control(
                smoothing_grid,
                row,
                column,
                label,
                widget,
            )
        smoothing_layout.addLayout(smoothing_grid)
        self._style_group_box(smoothing_group)
        layout.addWidget(smoothing_group)

        baseline_group = QGroupBox("Background / baseline")
        baseline_layout = QVBoxLayout(baseline_group)
        baseline_layout.setContentsMargins(6, 7, 6, 6)
        baseline_layout.setSpacing(4)
        self.btn_baseline = QPushButton("Baseline...")
        self._style_round_button(self.btn_baseline)
        self.btn_baseline.setEnabled(False)
        self.btn_baseline.setToolTip(
            "Open Baseline Controls for the active 1D profile."
        )
        self.btn_background = QPushButton("Background...")
        self._style_round_button(self.btn_background)
        self.btn_background.setEnabled(False)
        self.btn_background.setToolTip(
            "Open XPS Background Controls for linear, Shirley, or Tougaard "
            "background subtraction."
        )
        baseline_row = QHBoxLayout()
        baseline_row.setContentsMargins(0, 0, 0, 0)
        baseline_row.addWidget(self.btn_baseline)
        baseline_row.addWidget(self.btn_background)
        baseline_layout.addLayout(baseline_row)
        self._style_group_box(baseline_group)
        layout.addWidget(baseline_group)

        fitting_group = QGroupBox("Fitting")
        fitting_layout = QVBoxLayout(fitting_group)
        fitting_layout.setContentsMargins(6, 7, 6, 6)
        fitting_layout.setSpacing(4)
        self.btn_peak_fit = QPushButton("Peak fitting...")
        self._style_round_button(self.btn_peak_fit, primary=True)
        self.btn_peak_fit.setEnabled(False)
        self.btn_peak_fit.setToolTip(
            "Fit the active 1D profile with peaks (Voigt, Gaussian, "
            "Lorentzian, Doniach–Šunjić), edge steps and a background: XPS "
            "core levels and XAS edges"
        )
        fitting_row = QHBoxLayout()
        fitting_row.setContentsMargins(0, 0, 0, 0)
        fitting_row.addWidget(self.btn_peak_fit)
        fitting_row.addStretch()
        fitting_layout.addLayout(fitting_row)
        self._style_group_box(fitting_group)
        layout.addWidget(fitting_group)

        stitch_group = QGroupBox("Several spectra")
        stitch_layout = QVBoxLayout(stitch_group)
        stitch_layout.setContentsMargins(6, 7, 6, 6)
        self.btn_stitch = QPushButton("Stitch spectra...")
        self._style_round_button(self.btn_stitch)
        self.btn_stitch.setToolTip(
            "One wide spectrum from spectra whose energies overlap: those "
            "selected in the Data Browser"
        )
        stitch_layout.addWidget(self.btn_stitch)
        self._style_group_box(stitch_group)
        layout.addWidget(stitch_group)

        note = QLabel(
            "Activate a line, XPS, Z, or saved profile window to make it the "
            "operation target."
        )
        note.setWordWrap(True)
        set_label_role(note, "hint")
        layout.addStretch()
        layout.addWidget(note)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumSize(0, 0)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self._scroll = scroll
        # Process ▾ in a profile window opens the panel at one of these:
        # (group, the control that gets the keyboard focus).
        self._sections: dict[str, tuple[QWidget, QWidget]] = {
            "operations": (operations_group, self.operations_bar.btn_normalize_average),
            "smoothing": (smoothing_group, self.cmb_smoothing_algorithm),
            "baseline": (baseline_group, self.btn_baseline),
            "fitting": (fitting_group, self.btn_peak_fit),
        }

        self.operations_bar.result_ready.connect(self._emit_operation_result)
        self.operations_bar.remove_profile_requested.connect(
            self._remove_extra_profile
        )
        self.set_bar.member_changed.connect(self.set_member_requested)
        self.set_bar.set_changed.connect(lambda _set: self._show_set_operation())
        self.btn_set_apply.clicked.connect(self.apply_to_set)
        self.cmb_smoothing_algorithm.currentIndexChanged.connect(
            self._update_smoothing_parameter_state
        )
        self.btn_apply_smoothing.clicked.connect(
            self._apply_smoothing_from_panel
        )
        self.btn_baseline.clicked.connect(
            lambda: self.baseline_requested.emit(
                self._target,
                self._profile_type,
            )
        )
        self.btn_background.clicked.connect(
            lambda: self.background_requested.emit(
                self._target,
                self._profile_type,
            )
        )
        self.btn_stitch.clicked.connect(self.stitch_requested)
        self.btn_peak_fit.clicked.connect(
            lambda: self.peak_fit_requested.emit(
                self._target,
                self._profile_type,
            )
        )
        self._update_smoothing_parameter_state()

    @staticmethod
    def _style_group_box(group: QGroupBox) -> None:
        set_themed_style(group, "group_box")

    @staticmethod
    def _style_round_button(button: QPushButton, *, primary: bool = False) -> None:
        button.setMinimumHeight(24)
        button.setSizePolicy(
            QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        set_button_role(
            button,
            "primary" if primary else "neutral",
            radius=11,
            padding="2px 12px",
            bold=True,
        )

    def _add_smoothing_control(
        self,
        layout: QGridLayout,
        row: int,
        column: int,
        label_text: str,
        widget: QWidget,
    ) -> None:
        label = QLabel(label_text)
        set_themed_style(label, "small_hint")
        layout.addWidget(label, row, column)
        layout.addWidget(widget, row, column + 1)
        self._smoothing_labels[widget] = label

    def _set_smoothing_control_enabled(
        self,
        widget: QWidget,
        enabled: bool,
    ) -> None:
        widget.setEnabled(bool(enabled))
        label = self._smoothing_labels.get(widget)
        if label is not None:
            label.setEnabled(bool(enabled))

    def _update_smoothing_parameter_state(self) -> None:
        algorithm = str(self.cmb_smoothing_algorithm.currentData() or "binomial")
        uses_window = algorithm in {
            "box",
            "median",
            "savitzky_golay",
            "percentile",
            "minimum",
            "maximum",
            "hampel",
        }
        self._set_smoothing_control_enabled(
            self.spin_smoothing_window,
            uses_window,
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_passes,
            algorithm == "binomial",
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_sigma,
            algorithm in {"gaussian", "hampel"},
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_percentile,
            algorithm == "percentile",
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_polynomial,
            algorithm == "savitzky_golay",
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_span,
            algorithm == "loess",
        )
        self._set_smoothing_control_enabled(
            self.spin_smoothing_robust,
            algorithm == "loess",
        )
        self._set_smoothing_control_enabled(
            self.edit_smoothing_coefficients,
            algorithm == "custom",
        )

    def _smoothing_parameters(self) -> dict:
        return {
            "algorithm": str(
                self.cmb_smoothing_algorithm.currentData() or "binomial"
            ),
            "window": int(self.spin_smoothing_window.value()),
            "passes": int(self.spin_smoothing_passes.value()),
            "sigma": float(self.spin_smoothing_sigma.value()),
            "percentile": float(self.spin_smoothing_percentile.value()),
            "polynomial_order": int(self.spin_smoothing_polynomial.value()),
            "span_percent": float(self.spin_smoothing_span.value()),
            "robust_iterations": int(self.spin_smoothing_robust.value()),
            "coefficients": self.edit_smoothing_coefficients.text(),
        }

    def _apply_smoothing_from_panel(self) -> None:
        self.operations_bar.apply_smoothing(self._smoothing_parameters())

    def set_profile_target(
        self,
        target,
        *,
        label: str | None = None,
        profile_type: str = "line",
    ) -> None:
        self._target = target
        self._profile_type = str(profile_type or "line")
        self._follow_added_curves(getattr(target, "operations_bar", None))
        if target is None:
            self._target_label_text = "Target: no active 1D profile"
            self.lbl_target.setText(self._target_label_text)
            self.operations_bar.set_target(None, None)
            self.operations_bar.set_removal_controls_visible(False)
            self.btn_baseline.setEnabled(False)
            self.btn_background.setEnabled(False)
            self.btn_peak_fit.setEnabled(False)
            self.btn_apply_smoothing.setEnabled(False)
            return
        data_provider = getattr(target, "_operation_profile_data", None)
        plot_widget = getattr(target, "plot_widget", None)
        if not callable(data_provider) or plot_widget is None:
            self._target_label_text = "Target: no active 1D profile"
            self.lbl_target.setText(self._target_label_text)
            self.operations_bar.set_target(None, None)
            self.operations_bar.set_removal_controls_visible(False)
            self.btn_baseline.setEnabled(False)
            self.btn_background.setEnabled(False)
            self.btn_peak_fit.setEnabled(False)
            self.btn_apply_smoothing.setEnabled(False)
            return
        self._target_label_text = f"Target: {label or target.windowTitle()}"
        self.lbl_target.setText(self._target_label_text)
        self.operations_bar.set_target(plot_widget, data_provider)
        self._list_added_curves()
        self.operations_bar.set_removal_controls_visible(
            callable(getattr(target, "remove_dropped_profile", None))
        )
        self.btn_baseline.setEnabled(True)
        self.btn_background.setEnabled(True)
        self.btn_peak_fit.setEnabled(True)
        self.btn_apply_smoothing.setEnabled(True)

    def set_target_label(self, label: str) -> None:
        """The same target under another name: its dataset was renamed."""
        self._target_label_text = f"Target: {label}"
        self.lbl_target.setText(self._target_label_text)

    def refresh_target(self) -> None:
        self.set_profile_target(
            self._target,
            label=self._target_label_text.removeprefix("Target: "),
            profile_type=self._profile_type,
        )

    def show_section(self, name: str) -> None:
        """Scroll to one group of the panel ("operations", "smoothing",
        "baseline" or "fitting") and put the keyboard focus in it."""
        group, focus = self._sections.get(name, (None, None))
        if group is None:
            return
        self._scroll.ensureWidgetVisible(group, 0, 8)
        if focus is not None and focus.isEnabled():
            focus.setFocus(Qt.FocusReason.OtherFocusReason)

    # ------------------------------------------------------------- sets
    def set_sets(self, sets) -> None:
        """The sets of spectra to choose from (the main window keeps them
        current with the Data Browser)."""
        self.set_bar.set_sets(sets)
        self._show_set_operation()

    def apply_to_set(self) -> None:
        """Make the last operation on every spectrum of the set chosen."""
        spectrum_set = self.set_bar.current_set()
        operation = self.operations_bar.last_operation
        if spectrum_set is not None and operation is not None:
            self.set_operation_requested.emit(spectrum_set, dict(operation))

    def _show_set_operation(self) -> None:
        operation = self.operations_bar.last_operation
        label = operation_label(operation)
        self.btn_set_apply.setEnabled(bool(label))
        self.lbl_set_operation.setText(
            f"Last: {label}" if label else "Make an operation on one spectrum first"
        )
        self.lbl_set_operation.setToolTip(
            f"Apply to all makes {label} on each spectrum of the set" if label
            else "Mean = 1, Mean = 0, Region mean or maximum, Smooth or an "
            "expression of w1 on one spectrum; then Apply to all makes it "
            "on every spectrum of the set"
        )

    def _emit_operation_result(self, x, y, name: str, details: dict) -> None:
        self._show_set_operation()
        if self._target is None:
            return
        self.operation_result_requested.emit(
            self._target,
            self._profile_type,
            x,
            y,
            name,
            details,
        )

    def _follow_added_curves(self, bar) -> None:
        """List the curves added to the target's graph anew whenever they
        change there (``bar``: the graph's own): Remove works by their place."""
        if self._followed_bar is not None:
            try:
                self._followed_bar.extra_profiles_changed.disconnect(self._list_added_curves)
            except (RuntimeError, TypeError):  # its window was deleted
                pass
        self._followed_bar = bar
        if bar is not None:
            bar.extra_profiles_changed.connect(self._list_added_curves)

    def _list_added_curves(self) -> None:
        """What Remove can take off the graph: the curves added to it, not
        the comparison, which is w2 in expressions."""
        self.operations_bar.set_extra_profile_labels(
            [entry["name"] for entry in getattr(self._target, "_dropped_profiles", [])]
        )

    def _remove_extra_profile(self, index: int) -> None:
        target = self._target
        remover = getattr(target, "remove_dropped_profile", None)
        if callable(remover):
            remover(int(index))
            self.refresh_target()
