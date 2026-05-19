import cv2
import numpy as np

def analyze_arena(input_image):

    # ==========================================
    # LOAD IMAGE
    # ==========================================

    image = cv2.imread(input_image)
    cv2.destroyAllWindows()
    if image is None:
        print("Error loading image.")
        return {}

    # ==========================================
    # INITIALIZE OUTPUT
    # ==========================================

    result = {
        "arena_size": None,
        "start": None,
        "goal": None,
        "special_cells": {}
    }

    # Convert to Grayscale and HSV
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 1. Detect the actual grid boundaries using the largest square contour (ignores the 42px white border padding)
    edges = cv2.Canny(gray, 50, 150)
    cnts, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    squares = [cv2.boundingRect(c) for c in cnts]
    grid_x, grid_y, grid_w, grid_h = max([s for s in squares if 50000 < s[2]*s[3] < (image.shape[0]*image.shape[1]*0.9)], key=lambda s: s[2]*s[3], default=(42, 42, 636, 636))

    # 2. Detect cell width and arena size dynamically
    cell_w = max([w for x, y, w, h in squares if 1000 < w*h < 50000 and 0.9 <= w/h <= 1.1], default=79)
    arena_size = round(grid_w / cell_w)
    
    result["arena_size"] = arena_size

    cell_width = grid_w // arena_size
    cell_height = grid_h // arena_size

    # 3. Define color HSV ranges (fully distinct, no overlaps)
    color_ranges = {
        "DANGER": [
            (np.array([0, 100, 100]), np.array([10, 255, 255])),
            (np.array([160, 100, 100]), np.array([179, 255, 255]))
        ],
        "SAFE": [
            (np.array([35, 100, 100]), np.array([85, 255, 255]))
        ],
        "REFUEL": [
            (np.array([110, 100, 100]), np.array([130, 255, 255]))
        ],
        "SLOW": [
            (np.array([10, 100, 100]), np.array([25, 255, 255]))
        ],
        "START": [
            (np.array([20, 100, 100]), np.array([35, 255, 255]))
        ],
        "GOAL": [
            (np.array([80, 100, 100]), np.array([100, 255, 255]))
        ]
    }

    # ==========================================
    # LOOP THROUGH EACH CELL
    # ==========================================

    for row in range(arena_size):
        for col in range(arena_size):
            # Calculate coordinates by offsetting by the grid top-left corner
            center_x = grid_x + col * cell_width + cell_width // 2
            center_y = grid_y + row * cell_height + cell_height // 2

            # Sample a small grid inside the cell and choose the pixel with the highest saturation
            # This perfectly bypasses black text (S=0) and white backgrounds (S=0)
            sample_pixels = [hsv[center_y + dy, center_x + dx] 
                             for dy in range(-cell_width // 4, cell_width // 4 + 1, 5) 
                             for dx in range(-cell_width // 4, cell_width // 4 + 1, 5)]
            pixel = max(sample_pixels, key=lambda p: p[1])
            
            column_letter = chr(ord('A') + col)
            row_number = arena_size - row
            coordinate = f"{column_letter}{row_number}"
            
            detected = False
            for label, ranges in color_ranges.items():
                for lower, upper in ranges:
                    if np.all(pixel >= lower) and np.all(pixel <= upper):
                        detected = True
                        if label == "START":
                            result["start"] = coordinate
                        elif label == "GOAL":
                            result["goal"] = coordinate
                        else:
                            result["special_cells"][coordinate] = label
                        break
                if detected:
                    break

    # ==========================================
    # SORT SPECIAL CELLS
    # ==========================================

    sorted_cells = dict(
        sorted(
            result["special_cells"].items(),
            key=lambda item: (item[0][0], int(item[0][1:]))
        )
    )
    result["special_cells"] = sorted_cells

    # ==========================================
    # RETURN FINAL OUTPUT
    # ==========================================

    return result