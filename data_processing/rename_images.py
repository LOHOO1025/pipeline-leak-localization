"""
Batch rename image files in a directory using natural sort order.

Renames all images to sequential numbers (1.jpg, 2.jpg, ...) while
preserving the original file extensions. Uses natural sort to handle
mixed alphanumeric filenames correctly (e.g., 2.jpg < 10.jpg).
"""

import os
import re


def natural_sort_key(s):
    """
    Natural sort key: splits string into text/int chunks for correct
    numeric ordering (e.g., 'img10' comes after 'img2').
    """
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', s)]


def rename_images(folder_path):
    """
    Rename all image files in a directory to sequential numbers.

    Supported extensions: .jpg, .jpeg, .png, .gif, .bmp, .tiff, .webp

    Args:
        folder_path: Path to the directory containing images.
    """
    image_exts = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}

    all_files = [f for f in os.listdir(folder_path)
                 if os.path.isfile(os.path.join(folder_path, f))]
    image_files = [f for f in all_files
                   if os.path.splitext(f)[1].lower() in image_exts]

    if not image_files:
        print(f"No image files found in: {folder_path}")
        return

    image_files.sort(key=natural_sort_key)
    counter = 1

    for filename in image_files:
        ext = os.path.splitext(filename)[1].lower()
        new_name = f"{counter}{ext}"
        new_path = os.path.join(folder_path, new_name)
        old_path = os.path.join(folder_path, filename)

        # Handle filename conflicts
        while os.path.exists(new_path):
            counter += 1
            new_name = f"{counter}{ext}"
            new_path = os.path.join(folder_path, new_name)

        os.rename(old_path, new_path)
        print(f"Renamed: {filename} -> {new_name}")
        counter += 1


# ==================== Example Usage ====================
if __name__ == '__main__':
    target_folder = "path/to/your/image/folder"
    rename_images(target_folder)
    print("Renaming complete!")
