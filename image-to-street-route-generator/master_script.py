"""Run the complete Draw My Run workflow with explicit, traceable inputs.

Run interactively:
    python master.py

Run with command-line inputs:
    python master.py --image path/to/outline.png \
        --address "College Park, MD, USA" --distance 10000

Reuse only the map, but process a new image:
    python master.py --image new_outline.png --reuse-map

Reuse only the contour, but download a new map:
    python master.py --address "Baltimore, MD, USA" --distance 10000 \
        --reuse-contours

Reuse all previous inputs and placements (route-generation experiment only):
    python master.py --reuse-contours --reuse-map --reuse-placements

Important:
    New image or map inputs require a new placement search. Previously saved
    placement candidates are tied to both the contour and the downloaded map.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DISTANCE_M = 10_000

CONTOUR_FILE = PROJECT_DIR / "contour_paths.json"
GRAPH_FILE = PROJECT_DIR / "walking_network_projected.graphml"
MAP_METADATA_FILE = PROJECT_DIR / "walking_network_metadata.json"
PLACEMENT_FILE = PROJECT_DIR / "placement_candidates.json"
BEST_PLACEMENT_FILE = PROJECT_DIR / "best_placement.json"
RUNS_DIR = PROJECT_DIR / "route_runs"


class PipelineError(RuntimeError):
    """Raised when a pipeline stage cannot safely continue."""


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def threshold_value(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if not 0 <= number <= 255:
        raise argparse.ArgumentTypeError("must be between 0 and 255")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Turn an image outline into a walking route using a selected "
            "OpenStreetMap area. By default, every stage is run with the "
            "inputs supplied in this command or entered interactively."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", help="Input image path.")
    parser.add_argument("--address", help="Map center address or landmark.")
    parser.add_argument(
        "--distance",
        type=positive_int,
        help="Map download distance in meters.",
    )
    parser.add_argument(
        "--max-dimension",
        type=positive_int,
        default=1024,
        help="Maximum image width or height after normalization.",
    )
    parser.add_argument(
        "--threshold",
        type=threshold_value,
        help=(
            "Starting grayscale threshold (0-255). The image-processing stage "
            "will show this result for confirmation unless review is disabled."
        ),
    )
    parser.add_argument(
        "--no-threshold-review",
        action="store_true",
        help="Skip the interactive threshold preview and use --threshold (or 250).",
    )
    parser.add_argument(
        "--request-timeout",
        type=positive_int,
        default=600,
        help="Maximum HTTP/Overpass request timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--download-attempts",
        type=positive_int,
        default=3,
        help="Maximum outer attempts for transient map-download errors (default: 3).",
    )
    parser.add_argument(
        "--retry-delay",
        type=positive_int,
        default=60,
        help="Initial delay in seconds before a map-download retry; doubles each retry (default: 60).",
    )

    # Keep the old --skip-* spellings as aliases so existing commands do not
    # break, but describe them as reuse operations rather than silent skips.
    parser.add_argument(
        "--reuse-contours",
        "--skip-image-processing",
        dest="reuse_contours",
        action="store_true",
        help="Reuse contour_paths.json instead of processing an image.",
    )
    parser.add_argument(
        "--reuse-map",
        "--skip-map-download",
        dest="reuse_map",
        action="store_true",
        help="Reuse the existing projected walking network.",
    )
    parser.add_argument(
        "--reuse-placements",
        "--skip-placement-search",
        dest="reuse_placements",
        action="store_true",
        help=(
            "Reuse existing placements. Requires both --reuse-contours and "
            "--reuse-map because placements depend on both files."
        ),
    )

    args = parser.parse_args(argv)
    if args.max_dimension < 2:
        parser.error("--max-dimension must be at least 2")

    if args.reuse_contours and args.image:
        parser.error(
            "--image cannot be combined with --reuse-contours. The image "
            "would be ignored. Remove --reuse-contours to process the image."
        )
    if args.reuse_contours and args.threshold is not None:
        parser.error(
            "--threshold cannot be combined with --reuse-contours because "
            "the image-processing stage will not run."
        )
    if args.reuse_map and (args.address or args.distance is not None):
        parser.error(
            "--address/--distance cannot be combined with --reuse-map. Those "
            "values would be ignored. Remove --reuse-map to download a new map."
        )
    if args.reuse_placements and not (args.reuse_contours and args.reuse_map):
        parser.error(
            "--reuse-placements requires BOTH --reuse-contours and --reuse-map. "
            "Placements are calculated from the contour and the map, so they "
            "must be regenerated whenever either input changes."
        )

    return args


def prompt_required(label: str, example: str) -> str:
    """Prompt for a required value; do not silently choose a sample default."""
    try:
        value = input(f"{label} (for example: {example}): ").strip()
    except EOFError as error:
        raise PipelineError(
            f"No interactive input is available. Supply this value as a "
            f"command-line argument: {label}."
        ) from error
    if not value:
        raise PipelineError(
            f"{label} is required. No default image or location was selected."
        )
    return value


def prompt_distance() -> int:
    try:
        value = input(
            f"Map download distance in meters [{DEFAULT_DISTANCE_M}]: "
        ).strip()
    except EOFError as error:
        raise PipelineError(
            "No interactive input is available. Supply --distance."
        ) from error
    if not value:
        return DEFAULT_DISTANCE_M
    try:
        return positive_int(value)
    except argparse.ArgumentTypeError as error:
        raise PipelineError(f"Invalid map distance: {error}") from error


def resolve_image_path(raw_path: str) -> Path:
    image_path = Path(raw_path).expanduser()
    if image_path.is_absolute():
        resolved = image_path.resolve()
    else:
        caller_relative = image_path.resolve()
        project_relative = (PROJECT_DIR / image_path).resolve()
        if caller_relative.is_file():
            resolved = caller_relative
        elif project_relative.is_file():
            resolved = project_relative
        else:
            raise PipelineError(
                f"Could not find image '{raw_path}'. Checked:\n"
                f"  - {caller_relative}\n  - {project_relative}"
            )
    if not resolved.is_file():
        raise PipelineError(f"Input image does not exist: {resolved}")
    return resolved


def collect_inputs(
    args: argparse.Namespace,
) -> tuple[Path | None, str | None, int | None]:
    image_path: Path | None = None
    address: str | None = None
    distance: int | None = None

    if not args.reuse_contours:
        raw_image = args.image or prompt_required(
            "Input image path",
            "C:/Users/you/Pictures/my_outline.png or hourglass.png",
        )
        image_path = resolve_image_path(raw_image)

    if not args.reuse_map:
        address = args.address or prompt_required(
            "Map center (address or landmark)",
            "College Park, MD, USA",
        )
        if not address.strip():
            raise PipelineError("The map address cannot be blank.")
        distance = args.distance if args.distance is not None else prompt_distance()

    return image_path, address, distance


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise PipelineError(
            f"{description} was not created or could not be found:\n{path}"
        )


def remove_file_if_present(path: Path) -> None:
    if path.exists() and path.is_file():
        path.unlink()


def create_run_directory() -> Path:
    """Create a unique output directory without touching previous runs."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    # Microseconds make collisions extremely unlikely, and exist_ok=False
    # guarantees that an existing run is never overwritten.
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def read_json(path: Path, description: str) -> dict[str, Any]:
    require_file(path, description)
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise PipelineError(f"Could not read {description}: {error}") from error
    if not isinstance(data, dict):
        raise PipelineError(f"{description} must contain a JSON object.")
    return data


def validate_contours(expected_image: Path | None = None) -> None:
    contour_data = read_json(CONTOUR_FILE, "Contour data")
    paths = contour_data.get("paths")
    if not isinstance(paths, list) or not paths:
        raise PipelineError(
            "Image processing did not produce any usable contours. "
            "Try a high-contrast image with one clearly visible outline."
        )
    if len(paths) != 1:
        raise PipelineError(
            f"The image produced {len(paths)} separate contours, but the "
            "current route builder supports exactly one closed contour."
        )
    if not paths[0].get("closed", False):
        raise PipelineError("The extracted contour is not closed.")
    if len(paths[0].get("points", [])) < 3:
        raise PipelineError("The extracted contour has fewer than three points.")

    recorded_image = contour_data.get("source_image")
    if expected_image is not None and recorded_image:
        recorded_path = Path(recorded_image).expanduser().resolve()
        if os.path.normcase(str(recorded_path)) != os.path.normcase(str(expected_image)):
            raise PipelineError(
                "The contour file says it came from a different image than "
                "the one selected for this run. The old contour may have been "
                "reused accidentally. Delete contour_paths.json and rerun, "
                "or use --reuse-contours intentionally."
            )
    print(f"Contour verified: {len(paths[0]['points'])} points")
    if recorded_image:
        print(f"Contour source image: {recorded_image}")


def validate_map(expected_address: str | None = None, expected_distance: int | None = None) -> None:
    require_file(GRAPH_FILE, "Projected walking network")
    if expected_address is not None:
        metadata = read_json(MAP_METADATA_FILE, "Walking-network metadata")
        recorded_address = metadata.get("address")
        recorded_distance = metadata.get("distance_m")
        if recorded_address != expected_address or recorded_distance != expected_distance:
            raise PipelineError(
                "The downloaded-map metadata does not match the location and "
                "distance selected for this run. Refusing to use a stale map. "
                f"Expected {expected_address!r} / {expected_distance} m; "
                f"found {recorded_address!r} / {recorded_distance} m."
            )
        print(
            "Map verified: "
            f"{recorded_address} ({recorded_distance:,} m download distance)"
        )
    elif MAP_METADATA_FILE.is_file():
        metadata = read_json(MAP_METADATA_FILE, "Walking-network metadata")
        print(
            "Reusing saved map: "
            f"{metadata.get('address', 'unknown location')} "
            f"({metadata.get('distance_m', 'unknown')} m)"
        )
    else:
        print(
            "Reusing an existing map. Its original address is unknown because "
            "this GraphML file has no pipeline metadata."
        )


def validate_placements() -> None:
    placement_data = read_json(PLACEMENT_FILE, "Placement candidates")
    candidates = placement_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise PipelineError(
            "The placement search did not produce any candidates. Try a "
            "larger map or adjust WIDTHS_M / CENTER_STEP_M in best_placement.py."
        )
    print(f"Placement candidates ready: {len(candidates)}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(manifest: dict[str, Any], manifest_path: Path) -> None:
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def run_stage(
    label: str,
    script_name: str,
    arguments: list[str] | None = None,
) -> None:
    script_path = PROJECT_DIR / script_name
    require_file(script_path, f"Required script {script_name}")
    command = [sys.executable, str(script_path)]
    if arguments:
        command.extend(arguments)

    print("\n" + "=" * 72, flush=True)
    print(label, flush=True)
    print("=" * 72, flush=True)
    print("Executing:", " ".join(repr(part) for part in command), flush=True)

    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    try:
        subprocess.run(
            command,
            cwd=PROJECT_DIR,
            env=environment,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise PipelineError(
            f"Stage '{label}' failed with exit code {error.returncode}. "
            "Review the stage output above."
        ) from error


def print_final_summary(run_dir: Path) -> dict[str, Any]:
    summary_file = run_dir / "route_batch_summary.json"
    route_dir = run_dir / "route_candidates"
    summary = read_json(summary_file, "Route batch summary")
    successful = summary.get("ranked_successful_routes", [])
    failed_count = summary.get("failed_routes", 0)
    total_count = summary.get("total_candidates", len(summary.get("results", [])))

    print("\n" + "=" * 72)
    print("PIPELINE FINISHED")
    print("=" * 72)
    print(f"Candidates processed: {total_count}")
    print(f"Successful routes:    {len(successful)}")
    print(f"Failed routes:        {failed_count}")

    if not successful:
        print(
            "\nNo complete routes were generated. Check the failure messages "
            "in route_batch_summary.json."
        )
    else:
        best = successful[0]
        print("\nBest generated route")
        print(f"  Placement rank: {best.get('rank', '?')}")
        distance_m = best.get("route_length_m")
        shape_score = best.get("shape_score_m")
        coverage = best.get("target_coverage")
        if isinstance(distance_m, (int, float)):
            print(f"  Route distance: {distance_m / 1000:.2f} km")
        if isinstance(shape_score, (int, float)):
            print(f"  Shape score:    {shape_score:.2f} m (lower is better)")
        if isinstance(coverage, (int, float)):
            print(f"  Target coverage: {coverage * 100:.1f}%")
        print("\nBest route files")
        for key in ("route_only_file", "overlay_file", "route_file"):
            filename = best.get(key)
            if filename:
                print(f"  {route_dir / filename}")

    print(f"\nFull batch summary: {summary_file}")
    print(f"Run input manifest: {run_dir / 'pipeline_run.json'}")
    print(f"All results folder: {run_dir}")
    print("Inspect the route on a map before using it outdoors.")
    print("OpenStreetMap data © OpenStreetMap contributors (ODbL).")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    run_dir: Path | None = None
    manifest: dict[str, Any] | None = None
    manifest_path: Path | None = None

    print("=" * 72)
    print("DRAW MY RUN - MASTER PIPELINE")
    print("=" * 72)
    print("By default, all stages run from the inputs you enter below.")
    print("Pressing Enter at the image or address prompt is NOT a selection;")
    print("you must type a path and a map location.\n")

    try:
        image_path, address, distance = collect_inputs(args)

        required_scripts = [
            "image_processing.py",
            "download_map.py",
            "best_placement.py",
            "route_building.py",
        ]
        for script in required_scripts:
            require_file(PROJECT_DIR / script, f"Required script {script}")

        # A fresh directory is allocated for every execution. No previous
        # route output is deleted, including when files are being synced by
        # OneDrive or inspected in Explorer.
        run_dir = create_run_directory()
        manifest_path = run_dir / "pipeline_run.json"

        stages = {
            "image_processing": not args.reuse_contours,
            "map_download": not args.reuse_map,
            "placement_search": not args.reuse_placements,
            "route_generation": True,
        }

        print("\n" + "=" * 72)
        print("CONFIRMED INPUTS FOR THIS RUN")
        print("=" * 72)
        if image_path is not None:
            print(f"Input image:       {image_path}")
            print(f"Image SHA-256:     {sha256_file(image_path)}")
            print(
                "Threshold review:  "
                + ("DISABLED" if args.no_threshold_review else "INTERACTIVE")
            )
            if args.threshold is not None:
                print(f"Starting threshold: {args.threshold}")
        else:
            print("Input image:       REUSING contour_paths.json")
        if address is not None:
            print(f"Map center:        {address}")
            print(f"Map distance:      {distance:,} meters")
            print(f"Request timeout:   {args.request_timeout} seconds")
            print(f"Download attempts: {args.download_attempts}")
            print(f"Retry delay:       {args.retry_delay} seconds, then exponential backoff")
        else:
            print("Map:               REUSING walking_network_projected.graphml")
        for name, will_run in stages.items():
            print(f"{name.replace('_', ' ').title():20}: {'RUN' if will_run else 'REUSE EXISTING DATA'}")
        print(f"Results directory:  {run_dir}")

        if args.reuse_placements:
            print(
                "\nWARNING: Existing placement candidates will be reused. "
                "They were calculated from the existing contour and map, "
                "not from new image or location inputs."
            )

        manifest = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_dir.name,
            "output_directory": str(run_dir.relative_to(PROJECT_DIR)),
            "image_path": str(image_path) if image_path else None,
            "image_sha256": sha256_file(image_path) if image_path else None,
            "starting_threshold": args.threshold,
            "threshold_review_enabled": not args.no_threshold_review,
            "map_address": address,
            "map_distance_m": distance,
            "map_download_settings": {
                "request_timeout_s": args.request_timeout,
                "max_attempts": args.download_attempts,
                "initial_retry_delay_s": args.retry_delay,
                "retry_backoff": "exponential",
            },
            "reused_contours": args.reuse_contours,
            "reused_map": args.reuse_map,
            "reused_placements": args.reuse_placements,
            "stages_completed": [],
        }
        write_manifest(manifest, manifest_path)

        # Stage 1: process the selected image, or explicitly reuse old contours.
        if args.reuse_contours:
            print(f"\nReusing contour file: {CONTOUR_FILE}")
            validate_contours()
        else:
            assert image_path is not None
            # image_processing.py writes contour_paths.json only after the user
            # accepts a threshold. Keep the previous accepted contour intact
            # if the user cancels the review or image processing fails.
            image_processing_args = [
                str(image_path),
                "--max-dimension", str(args.max_dimension),
            ]
            if args.threshold is not None:
                image_processing_args.extend(["--threshold", str(args.threshold)])
            if args.no_threshold_review:
                image_processing_args.append("--no-threshold-review")
            else:
                image_processing_args.append("--interactive-threshold")

            run_stage(
                "[1/4] IMAGE PROCESSING",
                "image_processing.py",
                image_processing_args,
            )
            validate_contours(expected_image=image_path)

            contour_metadata = read_json(CONTOUR_FILE, "Contour data")
            manifest["accepted_threshold"] = contour_metadata.get("threshold")
            print(f"Accepted image threshold: {manifest['accepted_threshold']}")
        if args.reuse_contours:
            contour_metadata = read_json(CONTOUR_FILE, "Contour data")
            manifest["accepted_threshold"] = contour_metadata.get("threshold")
        manifest["stages_completed"].append("image_processing")
        write_manifest(manifest, manifest_path)

        # Stage 2: download the selected map, or explicitly reuse the old map.
        if args.reuse_map:
            print(f"\nReusing walking network: {GRAPH_FILE}")
            validate_map()
        else:
            assert address is not None and distance is not None
            remove_file_if_present(GRAPH_FILE)
            remove_file_if_present(MAP_METADATA_FILE)
            run_stage(
                "[2/4] WALKING NETWORK DOWNLOAD",
                "download_map.py",
                [
                    "--address", address,
                    "--distance", str(distance),
                    "--request-timeout", str(args.request_timeout),
                    "--max-attempts", str(args.download_attempts),
                    "--retry-delay", str(args.retry_delay),
                ],
            )
            validate_map(expected_address=address, expected_distance=distance)
        manifest["stages_completed"].append("map_download")
        write_manifest(manifest, manifest_path)

        # Placement data depends on BOTH the contour and graph. The argument
        # validation above prevents reusing placements if either was changed.
        if args.reuse_placements:
            print(f"\nReusing placement candidates: {PLACEMENT_FILE}")
            validate_placements()
        else:
            remove_file_if_present(PLACEMENT_FILE)
            remove_file_if_present(BEST_PLACEMENT_FILE)
            run_stage(
                "[3/4] AUTOMATIC PLACEMENT SEARCH",
                "best_placement.py",
            )
            validate_placements()
        manifest["stages_completed"].append("placement_search")
        write_manifest(manifest, manifest_path)

        # Route generation writes into this run's unique folder. Existing
        # runs are left untouched.
        run_stage(
            "[4/4] ROUTE GENERATION AND RANKING",
            "route_building.py",
            ["--output-dir", str(run_dir)],
        )
        summary = print_final_summary(run_dir)
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["route_summary"] = {
            "total_candidates": summary.get("total_candidates"),
            "successful_routes": summary.get("successful_routes"),
            "failed_routes": summary.get("failed_routes"),
        }
        manifest["status"] = "completed"
        write_manifest(manifest, manifest_path)
        return 0

    except (PipelineError, AssertionError) as error:
        if manifest is not None and manifest_path is not None:
            manifest["status"] = "failed"
            manifest["error"] = str(error)
            manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            try:
                write_manifest(manifest, manifest_path)
            except OSError:
                pass
        print(f"\nPIPELINE STOPPED: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if manifest is not None and manifest_path is not None:
            manifest["status"] = "interrupted"
            manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            try:
                write_manifest(manifest, manifest_path)
            except OSError:
                pass
        print("\nPipeline interrupted by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
