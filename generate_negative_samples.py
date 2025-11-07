
import argparse
import cv2
import numpy as np
import os
from pathlib import Path
import random


def generate_negative_samples(output_base, num_images=50, size=(224, 224), val_frac=0.2, seed=42):
    """Generate negative samples and split them into train/val under output_base.

    output_base: base directory, e.g. 'Data/False' -> will create 'Data/False/train' and 'Data/False/val'
    num_images: number of noise images to generate (in addition to 3 blanks)
    size: (h,w)
    val_frac: fraction of generated images to place into val
    """
    base = Path(output_base)
    train_dir = base / 'train'
    val_dir = base / 'val'
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    # Build list of images (as (name, array))
    imgs = []
    imgs.append(("neg_blank_black.png", np.zeros(size, dtype=np.uint8)))
    imgs.append(("neg_blank_white.png", np.ones(size, dtype=np.uint8) * 255))
    imgs.append(("neg_blank_gray.png", np.ones(size, dtype=np.uint8) * 128))

    for i in range(num_images):
        noise_img = np.random.randint(0, 256, size, dtype=np.uint8)
        imgs.append((f"neg_noise_{i:03d}.png", noise_img))

    total = len(imgs)
    n_val = int(total * val_frac)

    indices = list(range(total))
    rng.shuffle(indices)
    val_idx = set(indices[:n_val])

    written = 0
    for idx, (name, arr) in enumerate(imgs):
        dst = val_dir if idx in val_idx else train_dir
        # avoid overwriting existing files: add suffix if needed
        dst_path = dst / name
        k = 1
        while dst_path.exists():
            stem = Path(name).stem
            suf = Path(name).suffix
            dst_path = dst / f"{stem}_dup{k}{suf}"
            k += 1
        cv2.imwrite(str(dst_path), arr)
        written += 1

    print(f"Generated {written} negative samples: {total - n_val} train, {n_val} val under {base}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate negative samples split into train/val")
    parser.add_argument('--output-base', default=os.path.join('Data', 'False'), help='Base output dir (will create train/ and val/)')
    parser.add_argument('--num-images', type=int, default=50, help='Number of random-noise images to generate (in addition to 3 blanks)')
    parser.add_argument('--size', type=int, nargs=2, default=(224, 224), help='Output image size H W')
    parser.add_argument('--val-frac', type=float, default=0.2, help='Fraction of generated images to put into val set')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    generate_negative_samples(args.output_base, num_images=args.num_images, size=tuple(args.size), val_frac=args.val_frac, seed=args.seed)
