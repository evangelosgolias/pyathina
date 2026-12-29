from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from pyathina.file_checks import is_folder, whole_path
from pyathina.io import import_remarks, load_stack_auto, save_stack_tiff
from pyathina.processing import (
    ALIGNMENT_METHOD_CORRELATION,
    ALIGNMENT_METHOD_ECC,
    ALIGNMENT_METHOD_FEATURE,
    ALIGNMENT_METHOD_PHASE,
    ALIGNMENT_REFERENCE_CUMULATIVE,
    ALIGNMENT_REFERENCE_GLOBAL,
    align_stack_multi_roi_translation,
    align_stack_to_reference,
    available_worker_count,
    normalize_alignment_roi,
    suggest_alignment_rois,
)
from pyathina.source_files import is_source_file


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Headless batch alignment for athina stacks.",
    )
    parser.add_argument(
        "input_path",
        help=(
            "Input stack file (.h5/.hdf5/.ptyr/.tif/.tiff/.npy/.dat/.ibw, "
            "an STXM .hdr scan, or a .png/.jpg/.jpeg/.gif picture)"
        ),
    )
    parser.add_argument("output_path", help="Output aligned stack (.tif/.tiff or .npy)")
    parser.add_argument("--dataset-path", default=None, help="Optional HDF5 dataset path override")
    parser.add_argument("--reference-index", type=int, default=0, help="Reference frame index")
    parser.add_argument(
        "--method",
        choices=(
            ALIGNMENT_METHOD_PHASE,
            ALIGNMENT_METHOD_CORRELATION,
            ALIGNMENT_METHOD_ECC,
            ALIGNMENT_METHOD_FEATURE,
        ),
        default=None,
        help=(
            f"Alignment method (default: {ALIGNMENT_METHOD_ECC}, or "
            f"{ALIGNMENT_METHOD_CORRELATION} with several automatic ROIs)"
        ),
    )
    parser.add_argument(
        "--reference-mode",
        choices=(ALIGNMENT_REFERENCE_GLOBAL, ALIGNMENT_REFERENCE_CUMULATIVE),
        default=ALIGNMENT_REFERENCE_GLOBAL,
        help="Use one global reference or cumulative frame-to-frame alignment",
    )
    parser.add_argument("--upsample-factor", type=int, default=10, help="Sub-pixel upsample factor for phase correlation")
    parser.add_argument(
        "--workers",
        type=int,
        default=available_worker_count(),
        help="Worker threads to use. Defaults to all available CPUs; use 1 for serial execution.",
    )
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="Optional alignment ROI in pixel coordinates",
    )
    parser.add_argument(
        "--auto-roi",
        action="store_true",
        help=(
            "Automatically choose feature-rich ROIs for drift estimation. Several "
            f"ROIs only shift the layers, by {ALIGNMENT_METHOD_CORRELATION} or "
            f"{ALIGNMENT_METHOD_PHASE}"
        ),
    )
    parser.add_argument(
        "--auto-roi-size",
        type=int,
        default=None,
        help="Optional square automatic ROI size in pixels",
    )
    parser.add_argument(
        "--auto-roi-count",
        type=int,
        default=5,
        help="Number of automatic ROIs to combine for drift estimation",
    )
    parser.add_argument(
        "--auto-roi-samples",
        type=int,
        default=7,
        help="Number of stack layers sampled while validating automatic ROIs",
    )
    parser.add_argument("--allow-rotation", action="store_true", help="Allow rotation (registration methods)")
    parser.add_argument("--allow-scale", action="store_true", help="Allow scale (registration methods)")
    parser.add_argument("--allow-skew", action="store_true", help="Allow skew (registration methods)")
    parser.add_argument(
        "--mode",
        choices=("nearest", "constant", "reflect", "mirror", "wrap"),
        default="nearest",
        help="Border mode for the resampling step",
    )
    parser.add_argument("--cval", type=float, default=0.0, help="Constant fill value when mode=constant")
    parser.add_argument("--dtype", default="float32", help="Load dtype for the stack, e.g. float32 or uint16")
    parser.add_argument("--save-shifts", default=None, help="Optional .npy path for saving per-frame shifts")
    parser.add_argument("--save-transforms", default=None, help="Optional .npy path for saving per-frame 3x3 transforms")
    parser.add_argument(
        "--save-auto-roi",
        default=None,
        help="Optional JSON path for saving automatic ROI diagnostics",
    )
    return parser


def _save_npy(path: str | Path, values: np.ndarray) -> None:
    """``values`` at exactly this path, the one that was checked: by its name
    np.save wrote OUT.NPY as OUT.NPY.npy, which was the input, or the shifts."""
    with open(path, "wb") as handle:
        np.save(handle, values)


def _save_output_stack(path: Path, stack: np.ndarray) -> None:
    if path.suffix.lower() == ".npy":
        _save_npy(path, np.asarray(stack))
    else:
        save_stack_tiff(path, stack)


def _holds(dtype: np.dtype, value: float) -> bool:
    """Whether images of ``dtype`` can have ``value`` as a pixel."""
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        return bool(np.isfinite(value)) and value == int(value) and int(limits.min) <= int(value) <= int(limits.max)
    return dtype.kind not in "fc" or not np.isfinite(value) or abs(value) <= float(np.finfo(dtype).max)


def _what_the_type_loses(data: np.ndarray, dtype: np.dtype) -> tuple[str, bool]:
    """The range of the file's values when ``dtype`` cannot hold them (else
    ""), and whether it drops fractions."""
    whole = dtype.kind in "iu"
    limits = np.iinfo(dtype) if whole else np.finfo(dtype)
    low, high = np.inf, -np.inf
    missing = fractions = False
    for layer in data:
        known = layer[np.isfinite(layer)]
        missing |= known.size < layer.size
        if known.size:
            low, high = min(low, float(known.min())), max(high, float(known.max()))
            fractions |= whole and bool((known != np.trunc(known)).any())
    lowest, highest = float(limits.min), float(limits.max)
    # A whole number drops the fraction beyond its limit; float16 rounds to
    # its largest value up to half a step (16) beyond it.
    margin = 1.0 if whole else (highest - float(np.nextafter(limits.max, dtype.type(0)))) / 2
    # (The limits themselves: next to those of 64 bits float64 has no number
    # to compare with, and a file of such whole numbers was refused.)
    held = (low > lowest - margin or low == lowest) and (high < highest + margin or high == highest)
    if held and not (whole and missing):
        return "", fractions
    said = f"{low:.7g} to {high:.7g}" if low <= high else ""
    return " and ".join(filter(None, (said, "NaN or infinite" if whole and missing else ""))), fractions


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    # Before the run: it can take hours, and was lost over the name.
    if Path(args.output_path).suffix.lower() not in {".tif", ".tiff", ".npy"}:
        parser.error("the output path must end with .tif, .tiff or .npy")
    def not_the_input(path: str) -> None:
        if is_source_file(Path(path), {whole_path(args.input_path)}):
            parser.error(f"{path} is the input, which stays as it is: give another name")

    for name in ("save_shifts", "save_transforms"):
        path = getattr(args, name)
        if path and not path.endswith(".npy"):
            not_the_input(path)
            # As np.save names it: "--save-shifts scan" went over the input scan.npy.
            setattr(args, name, f"{path}.npy")
    outputs = [
        path for path in (args.output_path, args.save_shifts, args.save_transforms, args.save_auto_roi) if path
    ]
    for index, path in enumerate(outputs):
        if not is_folder(Path(path).parent):
            parser.error(f"there is no folder {Path(path).parent} to save {Path(path).name} in")
        not_the_input(path)
        # (OUT.npy is out.npy on most Macs and on Windows.)
        if str(whole_path(path)).casefold() in (str(whole_path(other)).casefold() for other in outputs[:index]):
            parser.error(f"{path} is given for two results: give each its own name")

    if args.save_auto_roi and not args.auto_roi:
        parser.error("--save-auto-roi saves what --auto-roi chose, and that is not given")
    unused = [f"--allow-{name}" for name in ("rotation", "scale", "skew") if getattr(args, f"allow_{name}")]
    if args.auto_roi and args.auto_roi_count > 1:
        # Several ROIs are combined into shifts: these were left out silently.
        if args.method in {ALIGNMENT_METHOD_ECC, ALIGNMENT_METHOD_FEATURE}:
            unused.insert(0, f"--method {args.method}")
        if unused:
            parser.error(
                f"--auto-roi with several ROIs only shifts the layers, and cannot use "
                f"{', '.join(unused)}; --auto-roi-count 1 can"
            )
    elif unused and args.method in {ALIGNMENT_METHOD_CORRELATION, ALIGNMENT_METHOD_PHASE}:
        parser.error(
            f"--method {args.method} only shifts the layers, and cannot use {', '.join(unused)}; "
            f"{ALIGNMENT_METHOD_ECC} and {ALIGNMENT_METHOD_FEATURE} can"
        )

    dtype = np.dtype(args.dtype)
    if dtype.kind in "iu" or dtype == np.float16:
        # Values beyond the type wrapped round (70000 counts became 4464 in
        # uint16), and the run went on as if they were the file's.
        # (In float64: single precision rounds 65534.999 to a whole number,
        # and its fraction went without a word.)
        read = load_stack_auto(args.input_path, dataset_path=args.dataset_path, dtype=np.float64)
        # (Complex data stay complex; a 4D dataset is refused below.)
        if not read.is_4d and not np.iscomplexobj(read.data):
            beyond, fractions = _what_the_type_loses(read.data, dtype)
            if beyond:
                parser.error(f"--dtype {dtype} cannot hold the values of the file ({beyond}); float32 can")
            if fractions:
                print(f"--dtype {dtype} drops the fractions of the values", file=sys.stderr, flush=True)
        del read
    stack = load_stack_auto(args.input_path, dataset_path=args.dataset_path, dtype=dtype)

    if stack.is_4d:
        parser.error("the input holds a 4D dataset; alignment needs one stack of images")
    if args.mode == "constant" and not _holds(stack.data.dtype, args.cval):
        # NaN became 0 counts in uint16, and 70000 became 65535: a border like data.
        parser.error(
            f"--cval {args.cval:g} is no value of the images, which are {stack.data.dtype}: "
            "give another, or another --dtype"
        )
    remarks = import_remarks([stack])
    if remarks:  # what the file lacks
        print(remarks.removeprefix("; "), file=sys.stderr, flush=True)
    total = int(stack.n_images)
    if args.auto_roi and args.roi is not None:
        parser.error("--auto-roi cannot be combined with --roi")

    roi = tuple(args.roi) if args.roi is not None else None
    if roi is not None and normalize_alignment_roi(roi, stack.shape2d) is None:
        # The whole image would be used instead, without a word.
        parser.error(
            f"--roi {' '.join(map(str, roi))} (X Y W H) leaves no region in images of "
            f"{stack.shape2d[1]} x {stack.shape2d[0]} pixels"
        )
    rois = None
    auto_roi_details = None
    if args.auto_roi:
        rois, auto_roi_details = suggest_alignment_rois(
            # Complex data: their magnitude, as the drift itself.
            np.abs(stack.data) if np.iscomplexobj(stack.data) else stack.data,
            reference_index=int(args.reference_index),
            roi_size=args.auto_roi_size,
            roi_count=int(args.auto_roi_count),
            sample_count=int(args.auto_roi_samples),
        )
        roi = rois[0]
        print(
            f"Automatic ROIs selected: {len(rois)} "
            f"(best x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]} "
            f"score={auto_roi_details['score']:.6g})",
            file=sys.stderr,
            flush=True,
        )

    def _progress(done: int, n_total: int) -> None:
        print(f"[{done}/{n_total}] aligned", file=sys.stderr, flush=True)

    if rois is not None and len(rois) > 1:
        aligned, shifts, transforms, transform_models = (
            align_stack_multi_roi_translation(
                stack.data,
                rois,
                reference_index=int(args.reference_index),
                method=args.method or ALIGNMENT_METHOD_CORRELATION,
                upsample_factor=int(args.upsample_factor),
                mode=str(args.mode),
                cval=float(args.cval),
                num_workers=max(1, int(args.workers)),
                reference_mode=str(args.reference_mode),
                progress_callback=_progress,
            )
        )
    else:
        aligned, shifts, transforms, transform_models = align_stack_to_reference(
            stack.data,
            reference_index=int(args.reference_index),
            roi=roi,
            method=args.method or ALIGNMENT_METHOD_ECC,
            upsample_factor=int(args.upsample_factor),
            allow_rotation=bool(args.allow_rotation),
            allow_scale=bool(args.allow_scale),
            allow_skew=bool(args.allow_skew),
            mode=str(args.mode),
            cval=float(args.cval),
            num_workers=max(1, int(args.workers)),
            reference_mode=str(args.reference_mode),
            progress_callback=_progress,
        )

    output_path = Path(args.output_path)
    _save_output_stack(output_path, aligned)

    if args.save_shifts:
        _save_npy(args.save_shifts, np.asarray(shifts, dtype=np.float64))
    if args.save_transforms:
        _save_npy(args.save_transforms, np.asarray(transforms, dtype=np.float32))
    if args.save_auto_roi and auto_roi_details is not None:
        Path(args.save_auto_roi).write_text(
            json.dumps(auto_roi_details, indent=2),
            encoding="utf-8",
        )

    print(
        f"Saved aligned stack to {output_path} using {max(1, int(args.workers))} worker(s) for {total} frames.",
        file=sys.stderr,
        flush=True,
    )
    if transform_models:
        unique_models = sorted(set(str(m) for m in transform_models))
        print(f"Transform models encountered: {', '.join(unique_models)}", file=sys.stderr, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
