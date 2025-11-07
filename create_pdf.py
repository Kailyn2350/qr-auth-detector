import os
from PIL import Image, ImageDraw
import math

# --- Configuration ---
source_dir = 'moire_images_light'
output_pdf = 'output_grid_padded_a4(10x10).pdf'
grid_layout = (10, 10)  # columns, rows
cell_padding_x = 0  # left/right padding
cell_padding_y = 40  # top/bottom padding (add space vertically)

# A4 dimensions in pixels at 300 DPI
A4_WIDTH = 2480
A4_HEIGHT = 3508

# --- Get Image List ---
image_files = [f for f in os.listdir(source_dir) if f.endswith('.png')]
if not image_files:
    print(f"No images found in '{source_dir}'.")
    exit()

# --- Calculate image placement and size ---
cell_width = A4_WIDTH // grid_layout[0]
cell_height = A4_HEIGHT // grid_layout[1]
grid_capacity = grid_layout[0] * grid_layout[1]

# --- Pagination ---
pages = math.ceil(len(image_files) / grid_capacity)
canvases = []

for p in range(pages):
    # Create a new white A4 canvas for this page
    canvas = Image.new('RGB', (A4_WIDTH, A4_HEIGHT), 'white')

    start = p * grid_capacity
    end = min(start + grid_capacity, len(image_files))

    for idx, filename in enumerate(image_files[start:end]):
        img_path = os.path.join(source_dir, filename)
        img = Image.open(img_path).convert('RGB')

        # Resize image to fit inside the padded cell, maintaining aspect ratio
        thumbnail_size = (
            cell_width - cell_padding_x,
            cell_height - cell_padding_y
        )
        img.thumbnail(thumbnail_size)

        # Create a new blank cell canvas
        cell_canvas = Image.new('RGB', (cell_width, cell_height), 'white')

        # Paste the resized image into the center of the cell canvas
        paste_x = (cell_width - img.width) // 2
        paste_y = (cell_height - img.height) // 2
        cell_canvas.paste(img, (paste_x, paste_y))

        # Add a border to the cell for easier cutting
        draw = ImageDraw.Draw(cell_canvas)
        draw.rectangle([0, 0, cell_width - 1, cell_height - 1], outline="gray")

        # Calculate position in grid for this page (use idx)
        row = idx // grid_layout[0]
        col = idx % grid_layout[0]

        # Paste the cell canvas onto the main A4 canvas
        final_paste_x = col * cell_width
        final_paste_y = row * cell_height
        canvas.paste(cell_canvas, (final_paste_x, final_paste_y))

    canvases.append(canvas)

# Save multi-page PDF
if len(canvases) == 1:
    canvases[0].save(output_pdf)
else:
    canvases[0].save(output_pdf, save_all=True, append_images=canvases[1:])

print(f"Successfully created '{output_pdf}' with {len(image_files)} images across {len(canvases)} page(s).")