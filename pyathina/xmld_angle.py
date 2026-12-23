"""What the map of an XMLD fit holds, and how its stack gets to the lab.

The light's angle x is the direction of its linear polarization in the lab,
counted anticlockwise as the sample is seen from the light. Each pixel's
signal is a wave in 2x, so the fit finds the light's angle where the signal
is largest, and 90° from it the one where it is smallest. The map shows one
of them, the largest unless the user asks for the other, and the formula
says which: ``K0 + K1*cos(2*(x - K2))`` has its largest signal at x = K2,
``K0 - K1*cos(2*(x - K2))`` its smallest. Both describe the same curve: the
data cannot tell which of the two angles the spin axis is.

The map's angles are the lab's, however the images lie: every pixel is fitted
on its own. To read them as directions on the image, it must lie as in the
lab. The camera flips the vertical axis and turns every image by its FoVRot;
the fit does the same once more (:class:`LabTurn`), which undoes it, and fits
the turned stack. An angle of the map is then the direction seen on it.

Or the fit only flips the stack, and leaves out the turn: the lab's direction
φ then lies along φ - FoVRot on the image. So the color wheel and the arrows
start turned by -FoVRot there (:func:`value_directions`): image and wheel
together are the lab's picture, turned as a whole. (Without the flip no turn
of the wheel would do: the camera's image is a mirror image.)

A formula can put K2 elsewhere on the curve. athina's until 1.33,
``K0 + K1*sin(2*(x + K2))``, has its largest signal at x = 45° - K2: its map
(a *phase* map) tells domains apart, but its values are no directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from pyathina.image_frame import (
    LAB_FLIP,
    LAB_TURN,
    NEGLIGIBLE_TURN,
    TURN_LEFT_KEY,
    Frame,
    common_frame,
    folded_turn,
    image_fov_rotations,
    images_of,
    turn_left,
    turn_to_lab,
    turned_in_athina,
)
from pyathina.image_operations import XMLD_K2_QUANTITIES, is_angle_map, rotate_stack
from pyathina.models import ImageStack
from pyathina.repeat_processing import history
from pyathina.xmld import (
    DEFAULT_XMLD_CONSTRAINTS,
    XMLD_LARGEST_FIT_FUNCTION,
    XMLD_SMALLEST_FIT_FUNCTION,
    _two_fold_model_form,
    compile_fit_function,
    parse_constraints,
)

LARGEST, SMALLEST = "largest", "smallest"
# The formula the fit's dialog writes for each choice.
FIT_FUNCTIONS = {
    LARGEST: XMLD_LARGEST_FIT_FUNCTION,
    SMALLEST: XMLD_SMALLEST_FIT_FUNCTION,
}


# --------------------------------------------------------------- formulas
def _folded(degrees):
    """Angles of the polarization, in (-90, 90]: θ and θ + 180° are one."""
    folded = 90.0 - np.mod(90.0 - np.asarray(degrees, dtype=np.float64), 180.0)
    return float(folded) if folded.ndim == 0 else folded


@lru_cache(maxsize=64)
def _wave(fit_function: str) -> tuple[float, float] | None:
    """(c, d) when ``fit_function`` is one wave in 2x whose phase K2 sets:
    with K1 > 0 its signal is largest at the light's angle c·K2 + d (degrees,
    d in (-90, 90]); None for any other formula."""
    try:
        model, names = compile_fit_function(fit_function)
        form = _two_fold_model_form(model, names)
    except (SyntaxError, ValueError):
        return None
    if form is None:
        return None
    # cos(2x + scale·K2 + phi) is 1 at x = -(scale·K2 + phi)/2.
    return -0.5 * form.scale, _folded(-0.5 * np.degrees(form.phi))


def is_wave(fit_function: str) -> bool:
    """Whether ``fit_function`` is one wave in 2x with its phase set by K2:
    then the exact fit solves it."""
    return _wave(fit_function) is not None


def _sign_of_k1(fit_function: str, constraints: str) -> int:
    """1 when the constraints keep K1 >= 0, -1 when they keep it <= 0, else
    0: then K2 can be either end of the wave."""
    try:
        _model, names = compile_fit_function(fit_function)
        lower, upper = parse_constraints(constraints, names)
    except (SyntaxError, ValueError):
        return 0
    if len(names) < 2:
        return 0
    return 1 if lower[1] >= 0.0 else -1 if upper[1] <= 0.0 else 0


def _largest_at(fit_function: str, constraints: str) -> tuple[float, float] | None:
    """(c, d): the signal is largest at the light's angle c·K2 + d, for the
    K1 the constraints allow; None when the formula does not say."""
    wave = _wave(fit_function)
    sign = _sign_of_k1(fit_function, constraints)
    if wave is None or sign == 0:
        return None
    c, d = wave
    return (c, d) if sign > 0 else (c, _folded(d + 90.0))


def signal_at_k2(fit_function: str, constraints: str = DEFAULT_XMLD_CONSTRAINTS) -> str:
    """"largest" or "smallest" when K2 is the light's angle with the largest
    or the smallest signal; "" when the formula puts it elsewhere."""
    at = _largest_at(fit_function, constraints)
    if at is None or at[0] != 1.0:
        return ""
    return {0.0: LARGEST, 90.0: SMALLEST}.get(at[1], "")


def k2_note(fit_function: str, constraints: str = DEFAULT_XMLD_CONSTRAINTS) -> str:
    """One sentence for the fit's dialog: what K2 is in this formula."""
    signal = signal_at_k2(fit_function, constraints)
    if signal:
        return f"K2 is the light's angle where the signal is {signal}."
    if _wave(fit_function) is None:
        return "What K2 means is up to this formula."
    at = _largest_at(fit_function, constraints)
    if at is None:
        return "Keep K1 >= 0: with K1 of either sign, K2 is not one angle."
    if abs(at[0]) == 0.5 and _range_of_k2(fit_function, constraints) < 2.0 * np.pi - 1e-6:
        # Within the usual -pi/2 to pi/2 it finds half of the waves only: the
        # other pixels end at a limit. (Short: a second line can be cut off.)
        return f"Signal largest at {_angle_text(*at)}: K2 needs -pi to pi here."
    return f"K2 is not the light's angle here: the signal is largest at {_angle_text(*at)}."


def _range_of_k2(fit_function: str, constraints: str) -> float:
    """How far K2 may go, in radians."""
    _model, names = compile_fit_function(fit_function)
    lower, upper = parse_constraints(constraints, names)
    return float(upper[2] - lower[2])


def _angle_text(c: float, d: float) -> str:
    """c·K2 + d as text: "45° − K2", "K2/2"."""
    k2 = "K2" if abs(c) == 1.0 else "K2/2"
    if d == 0.0:
        return k2 if c > 0 else f"−{k2}"
    if c < 0:
        return f"{d:g}° − {k2}".replace("-", "−")
    return f"{k2} {'+' if d > 0 else '−'} {abs(d):g}°"


# -------------------------------------------------------------- saved maps
# Steps after which every value is still an angle of the fit: they move, cut
# out, merge or smooth pixels (means of angles are circular). After any other
# (a threshold, a formula in the console) the values can be anything.
_KEEP_ANGLES = frozenset({
    "rotate_image", "rotate_image_from_metadata", "rotate_axes", "flip_stack", "set_dataset_scaling",
    "image_binning", "image_resampling", "partition_region", "partition_wave", "partition_layer",
    "equal_lateral_dimensions", "save_layer", "extract_images", "extract_image_to_folder", "remove_images",
    "extract_chunks", "split_chunks", "remove_chunks", "arrow_map_blocks",
    "apply_image_filter", "average_stack", "average_delete_stack", "mean_of_chunks", "swap_z_and_t", "slice",
    "drift_correction", "apply_saved_drift_corrections", "global_reference_drift", "linear_drift_correction",
    "manual_drift_image", "manual_cascade_drift", "manual_click_drift", "edit_data",
})
# Steps that put images of other datasets beside them, or in their place: with
# values of another unit the dataset has none afterwards. So has the result of
# a calculation, but for a mask (where(w2 > 0.1, w1, nan)), which keeps w1's.
_JOIN_ANGLES = frozenset({
    "append_images", "insert_images", "combine_stacks", "unpack_to_source",
    "image_calculation", "interactive_image_calculation",
})
ANGLE_QUANTITY = XMLD_K2_QUANTITIES[0]


def _keeps_angles(entry: dict, stack: ImageStack) -> bool:
    """Whether the values of ``stack`` are still angles after the step
    ``entry`` of its history (an unsharp mask goes beyond the angles beside
    a border)."""
    if entry.get("operation") in _JOIN_ANGLES:
        return is_angle_map(stack)
    return entry.get("operation") in _KEEP_ANGLES and entry.get("method") != "unsharp"


def fit_record(stack: ImageStack) -> dict | None:
    """The record of the XMLD fit whose K2 map ``stack`` is, or is a part or
    a turned or smoothed copy of; None for other data."""
    record = None
    for entry in history(stack):
        if entry.get("operation") == "xmld_map_fit":
            record = entry if entry.get("output_quantity") in XMLD_K2_QUANTITIES else None
        elif record is not None and not _keeps_angles(entry, stack):
            record = None
    kind = "" if record is None else record["output_quantity"]
    if kind and stack.data_array.attrs.get("quantity", kind) != kind:
        return None  # an image of phases was added to its angles
    return record


def _joined_angles(stack: ImageStack, quantity: str = ANGLE_QUANTITY) -> bool:
    """Whether ``stack`` was made of the angle maps of fits (Make stack, or a
    mask): it has no fit's record, but their quantity, which only maps of the
    light's angle have. ``quantity``: that of the phase maps instead."""
    return stack.data_array.attrs.get("quantity") == quantity and all(
        _keeps_angles(entry, stack) for entry in history(stack)
    )


def is_joined_phase(stack: ImageStack) -> bool:
    """Whether ``stack`` was made of a fit's phase map (a mask, Make stack):
    what its K2 is, only the record of the fit says, which stayed behind."""
    return _joined_angles(stack, XMLD_K2_QUANTITIES[1])


def _added_angle(record: dict) -> float:
    """The FoV rotation athina until 1.33 could add to the light's angles."""
    try:
        return float(record.get("fov_rotation_degrees", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def k2_meaning(stack: ImageStack) -> str:
    """What the values of a fit's K2 map are: "angle" (the light's), or
    "phase" when the formula, or an angle added to the light's (as athina
    could until 1.33), puts K2 elsewhere on the wave. "" for other data, and
    for a formula that does not say where K2 is."""
    record = fit_record(stack)
    if record is None:
        return "angle" if _joined_angles(stack) else ""
    formula = str(record.get("fit_function", "")), str(record.get("constraints", ""))
    if signal_at_k2(*formula) and _added_angle(record) == 0.0:
        return "angle"
    return "phase" if _largest_at(*formula) is not None else ""


def k2_period(stack: ImageStack) -> int:
    """The period of the K2 map of a fit in degrees: 180, as the light's
    angle has it, but 360 where the formula adds K2 to 2x and not to x, as
    ``K0 + K1*cos(2*x + K2)`` does: there K2 and K2 + 180° are 90° apart."""
    record = fit_record(stack)
    wave = None if record is None else _wave(str(record.get("fit_function", "")))
    return 360 if wave is not None and abs(wave[0]) == 0.5 else 180


def value_directions(stack: ImageStack) -> tuple[bool, float] | None:
    """(anticlockwise, offset): on the image of a fit's K2 map the value v
    stands for the light's angle that lies along v + offset there, or along
    offset - v when not anticlockwise. The light's angle is the one the map
    was asked for, or of the largest signal for a phase. None when the
    formula, or how the image lies, does not say."""
    record = fit_record(stack)
    left = turn_left(stack)
    if left is None or (record is None and not _joined_angles(stack)):
        return None
    at, added = (1.0, 0.0), 0.0
    if record is not None:
        formula = str(record.get("fit_function", "")), str(record.get("constraints", ""))
        at, added = at if signal_at_k2(*formula) else _largest_at(*formula), _added_angle(record)
    if at is None or abs(at[0]) != 1.0:
        return None
    sense, offset = at[0], at[1] - added
    # What brings the image to the lab, undone: from the lab's angle to the
    # direction on the image.
    turn, flip_y = left
    if flip_y:
        return sense < 0.0, _folded(turn - offset)
    return sense > 0.0, _folded(offset - turn)


def turn_not_made(stack: ImageStack) -> float | None:
    """The turn (degrees) to the lab that Fit XMLD map left out of the image
    of its K2 map ``stack``, as long as it is still left; else None."""
    record, left = fit_record(stack), turn_left(stack)
    given = None if record is None else record.get(TURN_LEFT_KEY)
    if not isinstance(given, (int, float)) or left is None or left[1]:
        return None
    return float(given) if abs(folded_turn(left[0] - given)) < NEGLIGIBLE_TURN else None


def zero_of_the_lab(stack: ImageStack) -> str:
    """Where 0° of the lab lies on the image of a fit's K2 map ``stack`` that
    was not turned, for the user: said when the function does not tell what
    K2 is, as nothing can start turned by it then. "" for other maps."""
    left = turn_not_made(stack)
    if left is None or k2_meaning(stack):
        return ""
    return f"This image was not turned by FoVRot: 0° of the lab is at {degrees_text(wheel_rotation(left))} on it."


# -------------------------------------------------------------- to the lab
@dataclass(frozen=True)
class LabTurn:
    """How a stack is brought from the camera's frame to the lab's before
    the fit: flipped first, then turned by ``fov_rotation`` degrees,
    counter-clockwise as seen. Without ``turn_image`` it is flipped only:
    the turn is left to the color wheel and the arrows on its maps."""

    fov_rotation: float = 0.0
    flip_y: bool = False
    flip_x: bool = False
    turn_image: bool = True

    @property
    def needed(self) -> bool:
        """Whether the stack's images change."""
        return self.flip_y or self.flip_x or (self.turn_image and self.fov_rotation % 360.0 != 0.0)

    @property
    def left(self) -> float:
        """The turn (degrees) left to the lab once it is applied."""
        return 0.0 if self.turn_image else folded_turn(self.fov_rotation)

    @property
    def suffix(self) -> str:
        """What the changed stack's name ends with: how its images lie."""
        return "_flipped" if self.left else "_lab"

    @property
    def made_for(self) -> str:
        """What its record says it was made for (see image_frame)."""
        return LAB_FLIP if self.left else LAB_TURN

    def apply(self, stack: ImageStack) -> ImageStack:
        turn = self.fov_rotation if self.turn_image else 0.0
        try:
            return rotate_stack(stack, turn, flip_y=self.flip_y, flip_x=self.flip_x)
        except ValueError as exc:
            raise ValueError(
                f"{stack.name} cannot be turned to the lab: {exc}\n\nWith FoVRot 0 and "
                "no flip it is fitted as it is."
            ) from exc

    def record(self) -> dict:
        """The settings the history keeps of the turn (as Rotate image…)."""
        return {
            "angle_degrees_counterclockwise": float(self.fov_rotation) if self.turn_image else 0.0,
            "vertical_flip": bool(self.flip_y),
            "horizontal_flip": bool(self.flip_x),
            **({TURN_LEFT_KEY: self.left} if self.left else {}),
        }


@dataclass(frozen=True)
class LabStart:
    """What the fit's dialog starts with: the turn, and a line on where it is
    from (a ``warning`` when the user should look). ``done``: the stack is in
    the lab already. ``asks``: the FoVRot is the user's to give; ``by_hand``
    is the turn made with Rotate image… that the field holds besides it."""

    turn: LabTurn
    note: str
    warning: bool = False
    done: bool = False
    asks: bool = False
    by_hand: float = 0.0


def degrees_text(angle: float) -> str:
    """"−13.21°": to a hundredth, without needless zeros."""
    return f"{round(float(angle), 2) + 0.0:g}°".replace("-", "−")


def wheel_rotation(left: float) -> float:
    """The rotation (degrees, counter-clockwise) of the color wheel, and the
    arrows' offset, on an image to which the turn ``left`` is missing to the
    lab: as much the other way. Of axes: above -90 up to 90."""
    return _folded(-float(left))


def lab_start(stack: ImageStack, last_fov_rotation: float | None = None) -> LabStart:
    """The turn Fit XMLD map offers for ``stack``, by its history and the
    FoVRot of its images: what is left to the lab (none when it is there),
    Flip y-axis and the FoVRot for images as the camera took them. The notes
    are short: a second line of the form is cut off on the Mac."""
    images, values = images_of(stack), image_fov_rotations(stack)
    if all(image.left == (0.0, False) for image in images):  # each by its own FoVRot
        return LabStart(LabTurn(), "Turned already: fitted as it is.", done=True)
    frame = common_frame([image.frame for image in images])
    corners = empty_corners(stack) and not turned_in_athina(stack)
    fov_rotation = float(np.median(values)) if values else 0.0
    if frame is not None and (values or frame.of == "lab"):
        turn, flip_y = turn_to_lab(frame, fov_rotation)
        start = LabTurn(turn, flip_y=flip_y)
        if frame.of == "camera" and max(values) - min(values) >= NEGLIGIBLE_TURN:
            span = f"{degrees_text(min(values))} to {degrees_text(max(values))}"
            return LabStart(start, f"The images differ in FoVRot: {span}.", warning=True)
        if frame.of == "camera" and any(image.fov_rotation is None for image in images):
            return LabStart(start, "FoVRot is not known of every image: check it.", warning=True)
        if not frame.untouched:
            return LabStart(start, "Rotated before: this is the turn left to the lab.")
        if corners:
            return LabStart(start, "From the metadata. Empty corners: turned already?", warning=True)
        return LabStart(start, "FoVRot from the metadata.")
    if values:
        # Offered is what would be left if nothing unknown had turned them.
        guessed = common_frame([image.frame for image in images_of(stack, guess=True)])
        turn, flip_y = turn_to_lab(guessed or Frame(), fov_rotation)
        return LabStart(
            LabTurn(0.0 if abs(turn) < NEGLIGIBLE_TURN else turn, flip_y=flip_y),
            "How the images lie is not known: check the turn.",
            warning=True,
        )
    given = 0.0 if last_fov_rotation is None else float(last_fov_rotation)
    if frame is not None and frame.flipped:
        return LabStart(LabTurn(), "Turned by hand before: in the lab already?", warning=True)
    if frame is not None and not frame.untouched:
        turned = degrees_text(frame.turn)
        return LabStart(
            LabTurn(folded_turn(given + frame.turn), flip_y=True),
            f"Not in the metadata: give it plus the {turned} it was rotated." if last_fov_rotation is None
            else f"The last FoVRot you gave, plus the {turned} it was rotated.",
            warning=True, asks=True, by_hand=frame.turn,
        )
    if frame is None:
        note = "Not in its history how the images lie: turned already?"
    elif corners:
        note = "Not in the metadata. Empty corners: turned already?"
    elif last_fov_rotation is not None:
        note = "Not in the metadata: the last one you gave."
    else:
        note = "Not in the metadata: give that of the images."
    return LabStart(LabTurn(given, flip_y=True), note, warning=True, asks=True)


def empty_corners(stack: ImageStack) -> bool:
    """Whether all four corners of the images are empty (NaN) in every
    layer, as after a turn: a hint that another program turned them."""
    corners = np.asarray(stack.data)[:, (0, 0, -1, -1), (0, -1, 0, -1)]
    return bool(np.isnan(corners).all())
