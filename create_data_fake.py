import argparse
import cv2
import numpy as np
import os
import shutil
from pathlib import Path


def list_images(input_dir):
    exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    for p in sorted(Path(input_dir).iterdir()):
        if p.suffix.lower() in exts and p.is_file():
            yield str(p)


def cluster_coords(coords, eps=10):
    """Cluster 1D coordinates into groups where adjacent elements differ by <= eps.
    Returns the list of cluster centers (mean of each cluster).
    """
    if len(coords) == 0:
        return []
    coords = sorted(coords)
    clusters = [[coords[0]]]
    for c in coords[1:]:
        if abs(c - clusters[-1][-1]) <= eps:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    centers = [int(round(sum(cl) / len(cl))) for cl in clusters]
    return centers


def is_meaningful(crop, nz_thresh=0.01, edge_thresh=0.005, var_thresh=50, comp_ratio_thresh=0.001):
    """Decide if a cropped cell (or image) contains meaningful content.
    Uses multiple simple heuristics (non-zero ratio, edge density, variance, largest component).
    """
    h, w = crop.shape[:2]
    area = h * w
    if area == 0:
        return False
    # binarize
    _, b = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    nz = cv2.countNonZero(b)
    nz_ratio = nz / area
    # edges
    edges = cv2.Canny(crop, 50, 150)
    edge_count = int(np.count_nonzero(edges))
    edge_ratio = edge_count / area
    # variance
    var = float(np.var(crop))
    # largest connected component area (exclude background label 0)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(b)
    max_comp_area = 0
    if num_labels > 1:
        # stats[0] is background
        max_comp_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
    comp_ratio = max_comp_area / area if area > 0 else 0

    if nz_ratio >= nz_thresh:
        return True
    if edge_ratio >= edge_thresh:
        return True
    if var >= var_thresh:
        return True
    if comp_ratio >= comp_ratio_thresh:
        return True
    return False


def extract_grid_cells(img_gray, debug=False):
    h, w = img_gray.shape[:2]

    # Preprocess
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 31, 10)

    # Morphological kernels sized relative to image dims
    v_kernel_h = max(3, h // 30)
    h_kernel_w = max(3, w // 30)

    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_h))
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_w, 1))

    v_lines = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel_v, iterations=1)
    h_lines = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel_h, iterations=1)

    grid = cv2.bitwise_or(v_lines, h_lines)

    # Intersections
    inter = cv2.bitwise_and(v_lines, h_lines)

    # Find intersection centroids
    cnts, _ = cv2.findContours(inter, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    xs = []
    ys = []
    for c in cnts:
        M = cv2.moments(c)
        if M['m00'] == 0:
            continue
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        xs.append(cx)
        ys.append(cy)

    if len(xs) < 2 or len(ys) < 2:
        # Not enough intersections detected to form a grid
        return [] , {'thr': thr, 'v_lines': v_lines, 'h_lines': h_lines, 'grid': grid, 'inter': inter}

    # cluster coordinates to form distinct grid lines
    eps_x = max(10, w // 100)
    eps_y = max(10, h // 100)
    grid_x = cluster_coords(xs, eps=eps_x)
    grid_y = cluster_coords(ys, eps=eps_y)

    # Ensure we have sorted unique coordinates
    grid_x = sorted(set([min(max(0, x), w - 1) for x in grid_x]))
    grid_y = sorted(set([min(max(0, y), h - 1) for y in grid_y]))

    cells = []
    # Build cells from adjacent grid lines
    for i in range(len(grid_y) - 1):
        for j in range(len(grid_x) - 1):
            y1 = grid_y[i]
            y2 = grid_y[i + 1]
            x1 = grid_x[j]
            x2 = grid_x[j + 1]
            # inset to avoid borders
            pad_x = max(1, (x2 - x1) // 20)
            pad_y = max(1, (y2 - y1) // 20)
            xa, xb = x1 + pad_x, x2 - pad_x
            ya, yb = y1 + pad_y, y2 - pad_y
            if xb - xa < 5 or yb - ya < 5:
                continue
            crop = img_gray[ya:yb, xa:xb]
            # filter empty crops (mostly background)
            # Use multi-heuristic filter to reject empty/meaningless crops
            if not is_meaningful(crop):
                continue
            cells.append(((i, j), (xa, ya, xb, yb), crop))

    debug_images = {'thr': thr, 'v_lines': v_lines, 'h_lines': h_lines, 'grid': grid, 'inter': inter}
    return cells, debug_images


def process_folder(input_dir='False_data', output_dir='output_cells_false', debug=False,
                   move_empty=False, exclude_dir='excluded_images',
                   min_image_nz=0.001, min_image_edge=0.0005, min_image_var=10, min_image_comp=0.0005):
    os.makedirs(output_dir, exist_ok=True)
    if move_empty:
        os.makedirs(exclude_dir, exist_ok=True)

    for img_path in list_images(input_dir):
        name = Path(img_path).stem
        out_sub = Path(output_dir) / name
        out_sub.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[WARN] Failed to read {img_path}, skipping.")
            continue

        # Quick image-level check: if the whole image is near-empty, skip/move it
        if not is_meaningful(img, nz_thresh=min_image_nz, edge_thresh=min_image_edge,
                             var_thresh=min_image_var, comp_ratio_thresh=min_image_comp):
            print(f"[SKIP] Image appears empty/meaningless: {img_path}")
            if move_empty:
                try:
                    dest = Path(exclude_dir) / Path(img_path).name
                    shutil.move(img_path, str(dest))
                    print(f"[MOVE] Moved to {dest}")
                except Exception as e:
                    print(f"[WARN] Failed to move {img_path}: {e}")
            continue

        cells, dbg = extract_grid_cells(img, debug=debug)
        if len(cells) == 0:
            print(f"[INFO] No grid cells extracted from {img_path} (found intersections: {len(dbg.get('inter', []))}).")
            if debug:
                # save debug images
                for k, v in dbg.items():
                    if v is None:
                        continue
                    cv2.imwrite(str(out_sub / f"debug_{k}.png"), v)
            continue

        for (r, c), (xa, ya, xb, yb), crop in cells:
            out_name = out_sub / f"{name}_r{r:03d}_c{c:03d}.png"
            cv2.imwrite(str(out_name), crop)

        print(f"[OK] {len(cells)} cells saved for {img_path} -> {out_sub}")


def main():
    parser = argparse.ArgumentParser(description='Extract grid-enclosed cells from images in a folder')
    parser.add_argument('--input', '-i', default='False_data', help='Input folder with images')
    parser.add_argument('--output', '-o', default='output_cells_false', help='Output folder for cell crops')
    parser.add_argument('--debug', '-d', action='store_true', help='Save debug intermediate images')
    parser.add_argument('--move-empty', action='store_true', help='Move images deemed empty to an exclude folder')
    parser.add_argument('--exclude-dir', default='excluded_images', help='Folder to move empty images into (when --move-empty)')
    parser.add_argument('--min-image-nz', type=float, default=0.001, help='Min non-zero ratio for an image to be considered meaningful')
    parser.add_argument('--min-image-edge', type=float, default=0.0005, help='Min edge-pixel ratio for an image to be considered meaningful')
    parser.add_argument('--min-image-var', type=float, default=10.0, help='Min grayscale variance for an image to be considered meaningful')
    parser.add_argument('--min-image-comp', type=float, default=0.0005, help='Min largest-component ratio for an image to be considered meaningful')
    args = parser.parse_args()

    process_folder(input_dir=args.input, output_dir=args.output, debug=args.debug,
                   move_empty=args.move_empty, exclude_dir=args.exclude_dir,
                   min_image_nz=args.min_image_nz, min_image_edge=args.min_image_edge,
                   min_image_var=args.min_image_var, min_image_comp=args.min_image_comp)


if __name__ == '__main__':
    main()