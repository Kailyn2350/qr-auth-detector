import os
import shutil
import argparse
import random
from pathlib import Path

"""prepare_data.py

Creates train/val splits under Data/True and Data/False from provided
`output_cells_true` and `output_cells_false` (or any source dirs). Optionally
adds "empty" false samples (e.g., images with no content) into the false
training set. Then calls the existing `augment_and_save` in `augment_data.py`
to produce `Data/True_aug` and `Data/False_aug` ready for `new_train_cnn.py`.

Usage example:
    python prepare_data.py --true-src output_cells_true --false-src output_cells_false \
        --empty-false excluded_images --val-split 0.2 --seed 42 --augment

This script copies files (does not move) so original folders are preserved.
"""


def list_images(folder: Path, recursive: bool = True):
    exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    if recursive:
        return [p for p in sorted(folder.rglob('*')) if p.suffix.lower() in exts and p.is_file()]
    else:
        return [p for p in sorted(folder.iterdir()) if p.suffix.lower() in exts and p.is_file()]


def _unique_dest(dst_dir: Path, name: str):
    dst = dst_dir / name
    if not dst.exists():
        return dst
    stem, suf = dst.stem, dst.suffix
    i = 1
    while True:
        cand = dst_dir / f"{stem}_copy{i}{suf}"
        if not cand.exists():
            return cand
        i += 1


def copy_split(src_dir, dst_train, dst_val, val_frac=0.2, seed=42, recursive=True):
    src = Path(src_dir)
    train_p = Path(dst_train)
    val_p = Path(dst_val)
    train_p.mkdir(parents=True, exist_ok=True)
    val_p.mkdir(parents=True, exist_ok=True)
    files = list_images(src, recursive=recursive)
    if not files:
        return 0, 0
    random.Random(seed).shuffle(files)
    n_val = int(len(files) * val_frac)
    val_files = files[:n_val]
    train_files = files[n_val:]
    for f in train_files:
        dst = _unique_dest(train_p, f.name)
        shutil.copy(f, dst)
    for f in val_files:
        dst = _unique_dest(val_p, f.name)
        shutil.copy(f, dst)
    return len(train_files), len(val_files)


def add_empty_false(empty_dir, dst_train, include_fraction=0.2, seed=42, max_copies_per_file=5):
    """Copy a subset of empty images into dst_train. include_fraction is the
    fraction of existing false-train_count to add as empty samples.
    """
    empty = list_images(Path(empty_dir)) if empty_dir and Path(empty_dir).exists() else []
    if not empty:
        return 0
    dst_train_p = Path(dst_train)
    existing = list_images(dst_train_p)
    target_n = int(len(existing) * include_fraction)
    rng = random.Random(seed)
    added = 0
    if target_n <= 0:
        return 0
    # We may copy files multiple times (up to max_copies_per_file) to reach target_n
    choices = []
    while len(choices) < target_n:
        f = rng.choice(empty)
        choices.append(f)
    for idx, f in enumerate(choices):
        # to avoid name collisions, append index
        dst_name = dst_train_p / f"{f.stem}_empty_copy{idx}{f.suffix}"
        shutil.copy(f, dst_name)
        added += 1
    return added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--true-src', default='output_cells_true', help='Source folder for true samples')
    parser.add_argument('--false-src', default='output_cells_false', help='Source folder for false samples')
    parser.add_argument('--empty-false', default='excluded_images', help='Folder with empty false images to include')
    parser.add_argument('--val-split', type=float, default=0.2, help='Validation split fraction')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--include-empty-fraction', type=float, default=0.2, help='Fraction of false-train to fill with empty samples')
    parser.add_argument('--augment', action='store_true', help='Run augment_and_save to produce Data/*_aug (requires augment_data.py)')
    parser.add_argument('--augment-num', type=int, default=4, help='Number of augmentations per image')
    parser.add_argument('--augment-seed', type=int, default=42)
    args = parser.parse_args()

    # Prepare directories
    data_root = Path('Data')
    true_train = data_root / 'True' / 'train'
    true_val = data_root / 'True' / 'val'
    false_train = data_root / 'False' / 'train'
    false_val = data_root / 'False' / 'val'

    # Clean and create
    for p in [true_train, true_val, false_train, false_val]:
        p.mkdir(parents=True, exist_ok=True)

    # Copy and split
    t_train, t_val = copy_split(args.true_src, true_train, true_val, val_frac=args.val_split, seed=args.seed)
    f_train, f_val = copy_split(args.false_src, false_train, false_val, val_frac=args.val_split, seed=args.seed)

    print(f"Copied True: train={t_train} val={t_val}")
    print(f"Copied False: train={f_train} val={f_val}")

    # Add empty false samples into false_train
    added = 0
    if args.empty_false and Path(args.empty_false).exists():
        added = add_empty_false(args.empty_false, false_train, include_fraction=args.include_empty_fraction, seed=args.seed)
        print(f"Added {added} empty false samples to {false_train}")
    else:
        print(f"No empty false folder found at {args.empty_false}; skipping adding empty samples.")

    # Optionally run augmentation
    if args.augment:
        print('Running augmentations...')
        # import here to reuse augment_and_save
        from augment_data import augment_and_save

        augment_and_save(str(true_train), str(data_root / 'True_aug'), num_augmentations=args.augment_num, base_seed=args.augment_seed, keep_original=True)
        augment_and_save(str(false_train), str(data_root / 'False_aug'), num_augmentations=args.augment_num, base_seed=args.augment_seed, keep_original=True)
        print('Augmentation done. Data/True_aug and Data/False_aug are ready.')

    # Summary
    print('\nSummary:')
    print(f' True train: {len(list_images(true_train))}  val: {len(list_images(true_val))}')
    print(f' False train: {len(list_images(false_train))}  val: {len(list_images(false_val))} (including {added} empty samples)')


if __name__ == '__main__':
    main()
