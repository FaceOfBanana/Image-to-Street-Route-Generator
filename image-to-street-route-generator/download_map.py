"""Download a pedestrian street network from OpenStreetMap using OSMnx.

The public Overpass API can be busy. This script gives each HTTP request a
longer timeout, preserves OSMnx's built-in rate limiting/cache, and retries a
small number of transient failures with progressively longer pauses.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import osmnx as ox
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import Timeout as RequestsTimeout


DEFAULT_DISTANCE_M = 10_000
DEFAULT_REQUEST_TIMEOUT_S = 600
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_RETRY_DELAY_S = 60


TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def positive_int(value: str) -> int:
    """Parse a strictly positive integer for argparse."""
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def configure_osmnx(request_timeout: int, output_dir: Path) -> None:
    """Configure OSMnx for patient, cached, rate-limited public API use."""
    ox.settings.requests_timeout = request_timeout

    # Keep OSMnx's status-endpoint slot checking enabled. Disabling this can
    # cause clients to send requests when the shared server is not ready.
    ox.settings.overpass_rate_limit = True

    # Cache successful responses so rerunning an identical download does not
    # needlessly request the same data again.
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(output_dir / "cache")

    # Display OSMnx/Overpass remarks and wait messages in the terminal.
    ox.settings.log_console = True
    ox.settings.log_level = logging.INFO


def is_transient_download_error(error: Exception) -> bool:
    """Return True only for network failures or transient HTTP server errors."""
    if isinstance(error, (RequestsTimeout, RequestsConnectionError)):
        return True

    message = str(error)
    status_matches = re.findall(
        r"(?:HTTP\s+status\s+code|status(?:\s+code)?|responded)\D{0,30}(\d{3})",
        message,
        flags=re.IGNORECASE,
    )
    return any(int(code) in TRANSIENT_HTTP_CODES for code in status_matches)


def download_walking_network(
    address: str,
    distance: int = DEFAULT_DISTANCE_M,
    request_timeout: int = DEFAULT_REQUEST_TIMEOUT_S,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay: int = DEFAULT_RETRY_DELAY_S,
    output_dir: Path | None = None,
) -> tuple[Any, Any]:
    """Download and project the walking network, retrying transient failures.

    OSMnx itself checks the Overpass status endpoint and retries common 429,
    502, and 504 responses. This outer retry handles transient errors that
    escape OSMnx, such as HTTP 503 and network read/connect timeouts.
    """
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent

    configure_osmnx(request_timeout=request_timeout, output_dir=output_dir)

    for attempt in range(1, max_attempts + 1):
        try:
            print(
                f"\nMap download attempt {attempt}/{max_attempts}. "
                f"HTTP/Overpass timeout: {request_timeout} seconds.",
                flush=True,
            )
            graph = ox.graph_from_address(
                address,
                dist=distance,
                dist_type="bbox",
                network_type="walk",
                simplify=False,
                retain_all=True,
            )
            projected_graph = ox.project_graph(graph)
            return graph, projected_graph

        except Exception as error:
            if not is_transient_download_error(error) or attempt >= max_attempts:
                raise

            # Wait at least one minute before retrying. The delay doubles on
            # each failure so repeated requests do not add pressure to an
            # already busy public service.
            wait_seconds = retry_delay * (2 ** (attempt - 1))
            print(
                "The map server/network returned a temporary error: "
                f"{error}\nWaiting {wait_seconds} seconds before retrying. "
                "No parallel requests will be sent.",
                flush=True,
            )
            time.sleep(wait_seconds)

    # The loop either returns or raises, but this protects static type checkers.
    raise RuntimeError("Map download ended unexpectedly.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download a pedestrian street network from OpenStreetMap."
    )
    parser.add_argument(
        "--address",
        default="Logan Circle, Washington, DC, USA",
        help="Address or landmark used as the center of the map download.",
    )
    parser.add_argument(
        "--distance",
        type=positive_int,
        default=DEFAULT_DISTANCE_M,
        help=f"Map download distance in meters (default: {DEFAULT_DISTANCE_M}).",
    )
    parser.add_argument(
        "--request-timeout",
        type=positive_int,
        default=DEFAULT_REQUEST_TIMEOUT_S,
        help=(
            "Maximum HTTP/Overpass request timeout in seconds "
            f"(default: {DEFAULT_REQUEST_TIMEOUT_S})."
        ),
    )
    parser.add_argument(
        "--max-attempts",
        type=positive_int,
        default=DEFAULT_MAX_ATTEMPTS,
        help=f"Maximum outer attempts for transient failures (default: {DEFAULT_MAX_ATTEMPTS}).",
    )
    parser.add_argument(
        "--retry-delay",
        type=positive_int,
        default=DEFAULT_RETRY_DELAY_S,
        help=(
            "Initial delay in seconds before retrying transient failures; "
            f"the delay doubles each time (default: {DEFAULT_RETRY_DELAY_S})."
        ),
    )
    parser.add_argument(
        "--save-unprojected",
        action="store_true",
        help="Also save the original geographic GraphML (large; not required later).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the downloaded street network after saving it.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    print("Downloading walking network from OpenStreetMap")
    print(f"Map center:                 {args.address}")
    print(f"Download distance:          {args.distance:,} meters")
    print(f"HTTP/Overpass timeout:      {args.request_timeout} seconds")
    print(f"Maximum outer attempts:     {args.max_attempts}")
    print(f"Initial retry delay:        {args.retry_delay} seconds")
    print("Overpass rate-limit checks: enabled")
    print("OSMnx response cache:       enabled")

    output_dir = Path(__file__).resolve().parent
    graph, projected_graph = download_walking_network(
        args.address,
        distance=args.distance,
        request_timeout=args.request_timeout,
        max_attempts=args.max_attempts,
        retry_delay=args.retry_delay,
        output_dir=output_dir,
    )

    print("\nNumber of nodes:", len(graph.nodes))
    print("Number of edges:", len(graph.edges))
    print("Projected CRS:", projected_graph.graph["crs"])

    projected_path = output_dir / "walking_network_projected.graphml"
    ox.save_graphml(projected_graph, filepath=str(projected_path))
    print("Projected graph saved to:", projected_path)

    # Record the actual CLI inputs. (Using args here also avoids relying on
    # undefined local variables, which the previous version did.)
    metadata = {
        "address": args.address,
        "distance_m": int(args.distance),
        "network_type": "walk",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "projected_crs": str(projected_graph.graph.get("crs", "unknown")),
        "request_timeout_s": int(args.request_timeout),
        "max_attempts": int(args.max_attempts),
        "retry_delay_s": int(args.retry_delay),
    }
    metadata_path = output_dir / "walking_network_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Map metadata saved to:", metadata_path)

    if args.save_unprojected:
        original_path = output_dir / "walking_network.graphml"
        ox.save_graphml(graph, filepath=str(original_path))
        print("Unprojected graph saved to:", original_path)

    if args.show:
        fig, _ = ox.plot_graph(
            graph,
            node_size=0,
            edge_linewidth=0.8,
            bgcolor="white",
            show=False,
            close=False,
        )
        fig.text(
            0.01,
            0.01,
            "Map data © OpenStreetMap contributors (ODbL)",
            fontsize=8,
        )
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
