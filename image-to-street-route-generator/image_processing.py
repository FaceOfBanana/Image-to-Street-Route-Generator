"""Convert an image into simplified contour paths for Draw My Run.

When run from a terminal, the script previews the processing result and lets
users try different grayscale thresholds before saving the final contour data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


DEFAULT_THRESHOLD = 250
PREVIEW_FILENAME = "threshold_preview.png"


def parse_threshold(value: str) -> int:
    """Parse an 8-bit grayscale threshold (0 through 255)."""
    try:
        threshold = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("threshold must be an integer") from error
    if not 0 <= threshold <= 255:
        raise argparse.ArgumentTypeError("threshold must be between 0 and 255")
    return threshold


def load_and_normalize(image_path: str | Path, max_dimension: int = 1024) -> Image.Image:
    """Load an image, composite transparency onto white, and resize if needed."""
    with Image.open(image_path) as original:
        # Handle transparent images by placing them on a white background.
        if (
            original.mode in ("RGBA", "LA")
            or (original.mode == "P" and "transparency" in original.info)
        ):
            rgba_image = original.convert("RGBA")
            white_background = Image.new(
                "RGBA", rgba_image.size, (255, 255, 255, 255)
            )
            normalized = Image.alpha_composite(
                white_background, rgba_image
            ).convert("RGB")
        else:
            normalized = original.convert("RGB")

    normalized.thumbnail(
        (max_dimension, max_dimension),
        Image.Resampling.LANCZOS,
    )
    return normalized


def create_binary_mask(image: Image.Image, threshold: int = DEFAULT_THRESHOLD) -> Image.Image:
    """Convert an image to a binary mask; dark pixels become black."""
    image_array = np.array(image)
    grayscale = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(
        grayscale,
        threshold,
        255,
        cv2.THRESH_BINARY,
    )
    return Image.fromarray(binary)


def clean_binary_mask(
    mask: Image.Image,
    kernel_size: int = 3,
    remove_noise: bool = True,
    fill_gaps: bool = False,
) -> Image.Image:
    """Remove small mask artifacts and optionally close small gaps."""
    if kernel_size < 1:
        raise ValueError("kernel_size must be at least 1")

    mask_array = np.array(mask)
    foreground = cv2.bitwise_not(mask_array)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_size, kernel_size),
    )

    if remove_noise:
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_OPEN,
            kernel,
            iterations=1,
        )

    if fill_gaps:
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1,
        )

    cleaned = cv2.bitwise_not(foreground)
    return Image.fromarray(cleaned)


def extract_contours(mask: Image.Image) -> tuple[Image.Image, list[np.ndarray]]:
    """Extract external contours and return a visual contour preview."""
    mask_array = np.array(mask.convert("L"))
    foreground = (mask_array < 128).astype(np.uint8)
    contours, _ = cv2.findContours(
        foreground,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    contour_preview = np.full(mask_array.shape, 255, dtype=np.uint8)
    cv2.drawContours(contour_preview, contours, -1, 0, thickness=2)
    return Image.fromarray(contour_preview), contours


def simplify_contours(
    contours: list[np.ndarray],
    width: int,
    height: int,
    epsilon_ratio: float = 0.002,
    min_area: float = 10,
) -> list[dict[str, Any]]:
    """Simplify contours and express their points in normalized coordinates."""
    paths: list[dict[str, Any]] = []

    sorted_contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True,
    )

    for contour in sorted_contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue

        epsilon = epsilon_ratio * perimeter
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        pixel_points = simplified.reshape(-1, 2)
        if len(pixel_points) < 3:
            continue

        normalized_points: list[list[float]] = []
        for x, y in pixel_points:
            normalized_x = float(x) / max(width - 1, 1)
            normalized_y = float(y) / max(height - 1, 1)
            normalized_points.append([
                round(normalized_x, 6),
                round(normalized_y, 6),
            ])

        paths.append({
            "closed": True,
            "area_pixels_squared": round(float(area), 2),
            "points": normalized_points,
        })

    return paths


def draw_simplified_paths(
    paths: list[dict[str, Any]],
    width: int,
    height: int,
) -> Image.Image:
    """Draw simplified normalized paths on a white canvas."""
    preview = np.full((height, width, 3), 255, dtype=np.uint8)

    for path in paths:
        pixel_points = []
        for x, y in path["points"]:
            pixel_x = round(x * (width - 1))
            pixel_y = round(y * (height - 1))
            pixel_points.append([pixel_x, pixel_y])

        points_array = np.array(
            pixel_points,
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(
            preview,
            [points_array],
            isClosed=path["closed"],
            color=(0, 0, 0),
            thickness=2,
        )

    return Image.fromarray(preview)


def process_image(image: Image.Image, threshold: int) -> dict[str, Any]:
    """Run all image-processing steps for one threshold without saving files."""
    mask = create_binary_mask(image, threshold=threshold)
    cleaned_mask = clean_binary_mask(
        mask,
        kernel_size=3,
        remove_noise=True,
        fill_gaps=False,
    )
    contour_image, contours = extract_contours(cleaned_mask)
    width, height = cleaned_mask.size
    paths = simplify_contours(contours, width, height)
    simplified_image = draw_simplified_paths(paths, width, height)

    before = np.array(mask)
    after = np.array(cleaned_mask)

    return {
        "mask": mask,
        "cleaned_mask": cleaned_mask,
        "contour_image": contour_image,
        "contours": contours,
        "paths": paths,
        "simplified_image": simplified_image,
        "changed_pixels": int(np.count_nonzero(before != after)),
        "width": width,
        "height": height,
    }


def create_preview_sheet(
    original: Image.Image,
    result: dict[str, Any],
    threshold: int,
) -> Image.Image:
    """Create a labeled five-stage preview for threshold review."""
    panel_width = 340
    panel_height = 270
    label_height = 38
    gap = 16
    margin = 18
    columns = 3
    rows = 2

    sheet_width = margin * 2 + columns * panel_width + (columns - 1) * gap
    sheet_height = (
        margin * 2
        + 54
        + rows * (panel_height + label_height)
        + (rows - 1) * gap
    )
    sheet = Image.new("RGB", (sheet_width, sheet_height), "#e9edf2")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    draw.text(
        (margin, margin),
        f"Threshold review: {threshold} / 255    |    Darker pixels become black",
        fill="#17212b",
        font=font,
    )

    panels = [
        ("Original image", original),
        ("Binary threshold mask", result["mask"]),
        ("Cleaned mask", result["cleaned_mask"]),
        ("Detected outer contours", result["contour_image"]),
        ("Simplified route outline", result["simplified_image"]),
    ]

    for index, (label, image) in enumerate(panels):
        row = index // columns
        column = index % columns
        x = margin + column * (panel_width + gap)
        y = margin + 48 + row * (panel_height + label_height + gap)

        draw.rounded_rectangle(
            (x, y, x + panel_width, y + label_height + panel_height),
            radius=8,
            fill="white",
            outline="#c7ced8",
            width=1,
        )
        draw.text((x + 10, y + 12), label, fill="#17212b", font=font)

        converted = image.convert("RGB")
        fitted = ImageOps.contain(
            converted,
            (panel_width - 16, panel_height - 16),
            method=Image.Resampling.LANCZOS,
        )
        image_x = x + (panel_width - fitted.width) // 2
        image_y = y + label_height + (panel_height - fitted.height) // 2
        sheet.paste(fitted, (image_x, image_y))

    draw.text(
        (margin, sheet_height - margin - 14),
        f"Detected contours: {len(result['contours'])}    |    Usable paths: {len(result['paths'])}",
        fill="#17212b",
        font=font,
    )
    return sheet


def prompt_threshold(default: int, *, allow_default: bool) -> int:
    """Prompt for and validate a threshold value."""
    while True:
        suffix = f" [{default}]" if allow_default else ""
        try:
            raw_value = input(f"Enter grayscale threshold (0-255){suffix}: ").strip()
        except EOFError as error:
            raise RuntimeError(
                "Threshold input is required in interactive mode. "
                "Use --no-threshold-review for non-interactive execution."
            ) from error

        if not raw_value and allow_default:
            return default
        if not raw_value:
            print("Please enter a threshold between 0 and 255.")
            continue

        try:
            return parse_threshold(raw_value)
        except argparse.ArgumentTypeError as error:
            print(f"Invalid threshold: {error}.")


def review_threshold(
    original: Image.Image,
    threshold: int,
    result: dict[str, Any],
    preview_path: Path,
) -> tuple[bool, int | None]:
    """Show a preview and ask whether to accept, retry, or cancel."""
    preview = create_preview_sheet(original, result, threshold)
    preview.save(preview_path)

    print(f"\nPreview saved to: {preview_path}")
    print("Opening the preview in your default image viewer...")
    try:
        viewer_opened = preview.show(title=f"Draw My Run - Threshold {threshold}")
    except Exception as error:  # Viewer availability varies by operating system.
        viewer_opened = False
        print(f"Could not launch the image viewer automatically: {error}")

    if viewer_opened is False:
        print("Open the preview file above to inspect the result.")

    print(f"Contours detected: {len(result['contours'])}")
    print(f"Usable paths:      {len(result['paths'])}")
    if len(result["paths"]) != 1:
        print(
            "Note: the current route builder requires exactly one usable "
            "closed contour. Adjust the threshold if this result is not suitable."
        )

    while True:
        try:
            choice = input(
                "Accept this threshold? [Y]es / [N]ew threshold / [Q]uit: "
            ).strip().lower()
        except EOFError as error:
            raise RuntimeError(
                "Could not read the threshold decision. "
                "Use --no-threshold-review for non-interactive execution."
            ) from error

        if choice in ("", "y", "yes"):
            return True, None
        if choice in ("n", "no"):
            next_threshold = prompt_threshold(threshold, allow_default=False)
            return False, next_threshold
        if choice in ("q", "quit", "cancel"):
            return False, None
        print("Please enter Y, N, or Q.")


def save_final_outputs(
    project_dir: Path,
    image: Image.Image,
    result: dict[str, Any],
    image_path: Path,
    threshold: int,
) -> Path:
    """Save the accepted processing artifacts and contour JSON."""
    outputs = {
        "normalized.png": image,
        "binary_mask.png": result["mask"],
        "cleaned_mask.png": result["cleaned_mask"],
        "contour_image.png": result["contour_image"],
        "simplified_paths.png": result["simplified_image"],
    }
    for filename, output_image in outputs.items():
        output_image.save(project_dir / filename)

    output_data = {
        "image_width": result["width"],
        "image_height": result["height"],
        "source_image": str(image_path.resolve()),
        "threshold": threshold,
        "paths": result["paths"],
    }
    contour_file = project_dir / "contour_paths.json"
    with contour_file.open("w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2)
    return contour_file


def show_matplotlib_stages(image: Image.Image, result: dict[str, Any]) -> None:
    """Optionally display a Matplotlib figure after the threshold is accepted."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 4))
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[1].imshow(result["mask"], cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Binary Mask")
    axes[2].imshow(result["cleaned_mask"], cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Cleaned Mask")
    axes[3].imshow(result["contour_image"], cmap="gray", vmin=0, vmax=255)
    axes[3].set_title("Contours")
    axes[4].imshow(result["simplified_image"])
    axes[4].set_title("Simplified Paths")
    for axis in axes:
        axis.axis("off")
    plt.tight_layout()
    plt.show()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert an input image into simplified contour paths."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default="hourglass.png",
        help="Path to an image (default: included hourglass.png sample).",
    )
    parser.add_argument(
        "--max-dimension",
        type=int,
        default=1024,
        help="Maximum width or height after normalization (default: 1024).",
    )
    parser.add_argument(
        "--threshold",
        type=parse_threshold,
        default=None,
        help=(
            "Starting grayscale threshold from 0 to 255. In interactive mode "
            "this is the initial value; otherwise the default is 250."
        ),
    )
    parser.add_argument(
        "--no-threshold-review",
        action="store_true",
        help="Skip preview confirmation and save using --threshold (or 250).",
    )
    parser.add_argument(
        "--interactive-threshold",
        action="store_true",
        help="Force the interactive threshold review loop.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also display a Matplotlib window after accepting the threshold.",
    )
    args = parser.parse_args(argv)

    if args.max_dimension < 2:
        parser.error("--max-dimension must be at least 2")
    if args.no_threshold_review and args.interactive_threshold:
        parser.error("--no-threshold-review cannot be combined with --interactive-threshold")

    project_dir = Path(__file__).resolve().parent
    image_path = Path(args.image).expanduser()
    if not image_path.is_absolute():
        if image_path.is_file():
            image_path = image_path.resolve()
        else:
            image_path = project_dir / image_path

    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    image = load_and_normalize(
        image_path,
        max_dimension=args.max_dimension,
    )

    interactive = args.interactive_threshold or (
        sys.stdin.isatty() and not args.no_threshold_review
    )
    threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLD
    if interactive:
        print("\nIMAGE THRESHOLD REVIEW")
        print("A higher threshold includes lighter/gray pixels as part of the dark foreground.")
        threshold = prompt_threshold(threshold, allow_default=True)

    preview_path = project_dir / PREVIEW_FILENAME
    while True:
        result = process_image(image, threshold)
        print("\n" + "=" * 64)
        print(f"IMAGE PROCESSING PREVIEW - THRESHOLD {threshold}")
        print("=" * 64)
        print("Pixels changed during cleaning:", result["changed_pixels"])
        print("Contours detected:", len(result["contours"]))
        print("Usable paths:", len(result["paths"]))
        for index, path in enumerate(result["paths"], start=1):
            print(f"Path {index}: {len(path['points'])} points")

        if not interactive:
            break

        accepted, next_threshold = review_threshold(
            image,
            threshold,
            result,
            preview_path,
        )
        if accepted:
            break
        if next_threshold is None:
            print("Image processing cancelled. No contour data was saved.")
            return 2
        threshold = next_threshold

    contour_file = save_final_outputs(
        project_dir,
        image,
        result,
        image_path,
        threshold,
    )

    if args.show:
        show_matplotlib_stages(image, result)

    print("\nAccepted threshold:", threshold)
    print("Contour data saved to:", contour_file)
    print("Processing images saved to:", project_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
