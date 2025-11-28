#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import numpy as np
import zarr
from tifffile import imwrite


def convert_to_ctc(
    zarr_path: str,
    out_root: str = "zarrdata",
    dataset_tail=("0", "0"),
    pad_width: int = 3,
):
    """
    Convert a Zarr laid out like <root>/<letter>/<seq>/0/0 -> (T, 1, 1, H, W)
    into CTC-style folders and TIFFs: out_root/<letter>_<seq>/t000.tif, ...

    Parameters
    ----------
    zarr_path : str
        Path to the .zarr root directory.
    out_root : str
        Destination root folder (will be created if missing).
    dataset_tail : tuple[str,str]
        The tail keys under each <letter>/<seq> that point to the array.
        Defaults to ("0","0") to match paths like A/1/0/0.
    pad_width : int
        Zero padding for t-indices, e.g. 3 -> t000.tif ... t093.tif
    """
    root = zarr.open(zarr_path, mode="r")
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # iterate top-level groups (e.g., A, B, C...)
    top_keys = sorted([k for k in root.group_keys()])
    if not top_keys:
        raise RuntimeError("No top-level groups found in Zarr root.")

    for letter in top_keys:
        g_letter = root[letter]
        # iterate sequence keys under each letter (e.g., "1", "2", ...)
        # sort numerically when possible
        seq_keys = list(g_letter.group_keys())
        if not seq_keys:
            print(f"[WARN] No sequences under '{letter}'. Skipping.")
            continue
        try:
            seq_keys = sorted(seq_keys, key=lambda s: int(s))
        except ValueError:
            seq_keys = sorted(seq_keys)

        for seq in seq_keys:
            # Resolve dataset path like A/1/0/0
            ds_path = "/".join((letter, seq, *dataset_tail))
            if ds_path not in root:
                print(f"[WARN] Dataset '{ds_path}' not found. Skipping.")
                continue

            arr = root[ds_path]

            # Expect shape like (T, 1, 1, H, W); handle slight variants defensively
            shape = arr.shape
            if len(shape) < 3:
                print(f"[WARN] Unexpected shape {shape} at '{ds_path}'. Skipping.")
                continue

            # Try to infer time dimension as axis 0 (as in your example)
            # and collapse singleton dims before H, W.
            # Expected: (T, 1, 1, H, W) -> per-frame arr[i, 0, 0]
            T = shape[0]
            out_dir = out_root / f"{letter}_{seq}"
            out_dir.mkdir(parents=True, exist_ok=True)

            print(f"[INFO] Writing {T} frames from '{ds_path}' -> '{out_dir}/tXXX.tif'")

            # Write frames one by one; Zarr loads lazily per slice
            for i in range(T):
                # slice safely: accept either (T, H, W) or (T, 1, 1, H, W) or (T, 1, H, W)
                frame = arr[i]
                # squeeze singleton axes but keep 2D image
                frame = np.squeeze(frame)
                if frame.ndim != 2:
                    # If it’s still not 2D, try taking the last two dims as image
                    frame = np.asarray(frame)
                    frame = frame.reshape((-1, frame.shape[-2], frame.shape[-1]))[0]

                fname = out_dir / f"t{str(i).zfill(pad_width)}.tif"
                imwrite(fname, frame, photometric="minisblack")
            print(f"[OK] {letter}_{seq} done.")

    print("[DONE] All sequences processed.")


def main():
    parser = argparse.ArgumentParser(
        description="Convert a hierarchical Zarr dataset into CTC-style TIFF sequences."
    )
    parser.add_argument(
        "zarr_path",
        help="Path to the Zarr root (e.g. fa92aee7.../fa92aee7....zarr)",
    )
    parser.add_argument(
        "--out-root",
        default="zarrdata",
        help="Output root folder (default: zarrdata)",
    )
    parser.add_argument(
        "--pad",
        type=int,
        default=3,
        help="Zero padding for t-index (default: 3 -> t000.tif)",
    )
    parser.add_argument(
        "--tail",
        nargs="*",
        default=["0", "0"],
        help="Dataset tail under <letter>/<seq> (default: 0 0, making paths like A/1/0/0)",
    )
    args = parser.parse_args()

    convert_to_ctc(
        zarr_path=args.zarr_path,
        out_root=args.out_root,
        dataset_tail=tuple(args.tail),
        pad_width=args.pad,
    )


if __name__ == "__main__":
    main()

