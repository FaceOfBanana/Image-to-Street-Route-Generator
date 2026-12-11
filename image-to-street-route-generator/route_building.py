
import argparse
import json
import math
from pathlib import Path
from datetime import datetime

import networkx as nx
import numpy as np
import osmnx as ox
import matplotlib.pyplot as plt

from pyproj import CRS
from shapely.geometry import LineString, Point
from scipy.spatial import cKDTree


# ============================================================
# 1. LOAD THE INPUT FILES
# ============================================================

def load_route_inputs():
    """
    Load multiple placement candidates and the street graph.
    """

    folder = Path(__file__).resolve().parent

    placement_file = folder / "placement_candidates.json"

    graph_file = (
        folder / "walking_network_projected.graphml"
    )

    if not placement_file.exists():
        raise FileNotFoundError(
            f"Missing placement file: {placement_file}"
        )

    if not graph_file.exists():
        raise FileNotFoundError(
            f"Missing graph file: {graph_file}"
        )

    with open(placement_file, "r", encoding="utf-8") as file:
        placement_data = json.load(file)

    G = ox.load_graphml(filepath=graph_file)

    if not ox.projection.is_projected(G.graph["crs"]):
        raise ValueError("The graph must use projected coordinates.")

    # Check coordinate-system compatibility
    saved_crs = placement_data.get("coordinate_system")

    if saved_crs:
        if CRS.from_user_input(saved_crs) != CRS.from_user_input(
            G.graph["crs"]
        ):
            G = ox.project_graph(G, to_crs=saved_crs)

    candidates = placement_data["candidates"]

    if not candidates:
        raise ValueError("No placement candidates found.")

    return candidates, G

def create_target_line(paths):
    """
    Convert a candidate's contour coordinates into a LineString.
    """

    if len(paths) != 1:
        raise ValueError(
            "Currently, only one closed contour is supported."
        )

    path = paths[0]

    if not path["closed"]:
        raise ValueError("The contour must be closed.")

    coordinates = [
        tuple(point) for point in path["points"]
    ]

    if len(coordinates) < 3:
        raise ValueError("Not enough contour points.")

    if coordinates[0] != coordinates[-1]:
        coordinates.append(coordinates[0])

    line = LineString(coordinates)

    if line.is_empty or line.length <= 0:
        raise ValueError("Invalid contour geometry.")

    return line


# ============================================================
# 2. SAMPLE THE TARGET CONTOUR
# ============================================================

def sample_contour(target_line, spacing_m=100):
    """
    Generate evenly spaced points around a closed contour.

    Returns:
        A NumPy array of sample coordinates.
        The approximate contour distance between samples.
    """

    perimeter = target_line.length

    if perimeter <= 0:
        raise ValueError("Contour perimeter must be positive.")

    # Determine the number of sample points
    sample_count = max(
        8,
        math.ceil(perimeter / spacing_m)
    )

    # Distribute samples evenly around the contour
    distances = np.arange(sample_count) * (
        perimeter / sample_count
    )

    sample_points = []

    for distance in distances:

        point = target_line.interpolate(float(distance))

        sample_points.append([
            point.x,
            point.y
        ])

    actual_spacing = perimeter / sample_count

    return np.array(sample_points), actual_spacing


# ============================================================
# 3. SELECT A CONNECTED PEDESTRIAN NETWORK COMPONENT
# ============================================================

def select_best_connected_component(
    G,
    sample_points,
    max_snap_distance_m=300,
    components=None,
    max_components_to_check=100,
):
    """Choose one connected street-network component for the whole contour.

    A contour should not be snapped to a mixture of disconnected street
    islands. Doing so can make every anchor appear close to a road while no
    continuous route exists between those roads.

    The function tests the largest components and selects the component that
    can reach the greatest number of contour samples within the snap limit.
    Ties are broken by average snapping distance, then component size.

    Returns:
        A subgraph view containing only the chosen component, plus diagnostic
        information about how well it covers the contour.
    """

    if G.is_directed():
        component_iter = nx.weakly_connected_components(G)
    else:
        component_iter = nx.connected_components(G)

    if components is None:
        components = sorted(component_iter, key=len, reverse=True)
    else:
        components = list(components)

    components_to_check = [
        component for component in components[:max_components_to_check]
        if len(component) >= 2
    ]

    if not components_to_check:
        raise ValueError(
            "The walking network does not contain a connected component "
            "with at least two nodes. Download a larger walking network."
        )

    best_component = None
    best_distances = None
    best_key = None

    for component in components_to_check:
        node_ids = list(component)
        coordinates = np.asarray(
            [
                [G.nodes[node]["x"], G.nodes[node]["y"]]
                for node in node_ids
            ],
            dtype=float,
        )

        tree = cKDTree(coordinates)
        nearest_distances, _ = tree.query(sample_points, k=1)
        nearest_distances = np.asarray(nearest_distances, dtype=float)

        covered_count = int(
            np.count_nonzero(nearest_distances <= max_snap_distance_m)
        )
        mean_distance = float(np.mean(nearest_distances))
        maximum_distance = float(np.max(nearest_distances))

        # Maximize coverage first, then prefer the component requiring less
        # snapping. Component size is only a final tie-breaker.
        score = (
            covered_count,
            -mean_distance,
            -maximum_distance,
            len(component),
        )

        if best_key is None or score > best_key:
            best_key = score
            best_component = component
            best_distances = nearest_distances

    assert best_component is not None
    assert best_distances is not None

    anchor_count = len(sample_points)
    covered_count = int(
        np.count_nonzero(best_distances <= max_snap_distance_m)
    )

    diagnostics = {
        "component_nodes": int(len(best_component)),
        "components_checked": int(len(components_to_check)),
        "anchor_count": int(anchor_count),
        "anchors_within_snap_limit": int(covered_count),
        "mean_nearest_snap_m": float(np.mean(best_distances)),
        "maximum_nearest_snap_m": float(np.max(best_distances)),
        "snap_limit_m": float(max_snap_distance_m),
    }

    if covered_count != anchor_count:
        missing_indices = np.flatnonzero(
            best_distances > max_snap_distance_m
        )
        worst_examples = sorted(
            (
                (int(index), float(best_distances[index]))
                for index in missing_indices
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
        examples_text = "; ".join(
            f"anchor {index}: {distance:.1f} m"
            for index, distance in worst_examples
        )

        raise ValueError(
            "No single connected walking-network component is close enough "
            f"to the entire contour. The best component covers "
            f"{covered_count}/{anchor_count} anchors within "
            f"{max_snap_distance_m:.0f} m. "
            f"Mean nearest distance: {diagnostics['mean_nearest_snap_m']:.1f} m; "
            f"worst distance: {diagnostics['maximum_nearest_snap_m']:.1f} m. "
            f"Farthest missed anchors: {examples_text}. "
            "Try increasing MAX_SNAP_DISTANCE_M modestly, downloading a "
            "larger/denser walking network, or selecting a different placement. "
            "The program will not invent off-road connections between "
            "disconnected streets."
        )

    print(
        "Selected connected walking component: "
        f"{diagnostics['component_nodes']:,} nodes; "
        f"all {anchor_count} anchors within {max_snap_distance_m:.0f} m; "
        f"mean nearest-road distance "
        f"{diagnostics['mean_nearest_snap_m']:.1f} m."
    )

    # A NetworkX subgraph view avoids duplicating a potentially large OSMnx
    # graph in memory. It remains fully usable by shortest-path algorithms.
    return G.subgraph(best_component), diagnostics


# ============================================================
# 3. FIND CANDIDATE STREET NODES
# ============================================================

def find_candidate_nodes(
    G,
    sample_points,
    candidate_count=4,
    max_snap_distance_m=300,
):
    """Find nearby street nodes for every contour sample.

    This function is intended to receive the single connected component
    selected by select_best_connected_component(). A KD-tree avoids scanning
    every graph node separately for every contour anchor.
    """

    node_ids = list(G.nodes)
    if not node_ids:
        raise ValueError("The selected walking component contains no nodes.")

    node_coordinates = np.asarray(
        [[G.nodes[node]["x"], G.nodes[node]["y"]] for node in node_ids],
        dtype=float,
    )

    k = min(max(1, int(candidate_count)), len(node_ids))
    tree = cKDTree(node_coordinates)
    distances, indices = tree.query(sample_points, k=k)

    # scipy returns one-dimensional arrays when k == 1. Normalize both
    # outputs so the candidate-building loop has one consistent shape.
    distances = np.asarray(distances, dtype=float)
    indices = np.asarray(indices, dtype=int)
    if distances.ndim == 1:
        distances = distances[:, np.newaxis]
        indices = indices[:, np.newaxis]

    candidate_layers = []
    nearest_distances = []

    for sample_index in range(len(sample_points)):
        candidates = []

        for distance, node_index in zip(
            distances[sample_index], indices[sample_index]
        ):
            distance = float(distance)
            if distance > max_snap_distance_m:
                continue

            node = node_ids[int(node_index)]
            candidates.append({
                "node": node,
                "snap_distance_m": distance,
                "x": float(node_coordinates[int(node_index), 0]),
                "y": float(node_coordinates[int(node_index), 1]),
            })

        if not candidates:
            nearest_distance = float(distances[sample_index, 0])
            raise ValueError(
                f"Contour sample {sample_index} has no street node within "
                f"{max_snap_distance_m:.0f} m in the selected connected "
                f"component. The nearest node is {nearest_distance:.1f} m away."
            )

        candidate_layers.append(candidates)
        nearest_distances.append(candidates[0]["snap_distance_m"])

    return candidate_layers, nearest_distances


# ============================================================
# 4. PRECOMPUTE CONNECTION COSTS
# ============================================================

def build_transition_costs(
    G,
    candidate_layers,
    target_spacing_m,
    detour_weight=2.0
):
    """
    Calculate shortest road distances between candidates
    at consecutive contour positions.

    Also penalize routes that require excessive detours.
    """

    transition_matrices = []

    sample_count = len(candidate_layers)

    print("\nCalculating possible street connections...")

    for i in range(sample_count):

        next_i = (i + 1) % sample_count

        current_candidates = candidate_layers[i]
        next_candidates = candidate_layers[next_i]

        matrix = np.full(
            (len(current_candidates), len(next_candidates)),
            np.inf
        )

        for a, current in enumerate(current_candidates):

            for b, next_candidate in enumerate(next_candidates):

                source = current["node"]
                target = next_candidate["node"]

                try:
                    # Dijkstra calculates the shortest road distance
                    road_distance = nx.shortest_path_length(
                        G,
                        source=source,
                        target=target,
                        weight="length",
                        method="dijkstra"
                    )

                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue

                # Penalize travel distance beyond the target interval
                detour = max(
                    0,
                    road_distance - target_spacing_m
                )

                transition_cost = (
                    road_distance + detour_weight * detour
                )

                matrix[a, b] = transition_cost

        transition_matrices.append(matrix)

        if (i + 1) % 10 == 0:
            print(
                f"Processed {i + 1}/{sample_count} "
                "contour intervals."
            )

    return transition_matrices


# ============================================================
# 5. SELECT THE BEST SEQUENCE OF STREET NODES
# ============================================================

def optimize_node_sequence(
    candidate_layers,
    transition_matrices,
    snap_weight=3.0
):
    """
    Use dynamic programming to find a low-cost sequence
    of connected street nodes around the closed contour.
    """

    sample_count = len(candidate_layers)

    best_total_cost = float("inf")
    best_sequence = None

    # Try every possible starting candidate
    for start_index in range(len(candidate_layers[0])):

        first_candidate = candidate_layers[0][start_index]

        # Initial cost is the distance from the first contour
        # point to its selected street node.
        previous_costs = np.full(
            len(candidate_layers[0]),
            np.inf
        )

        previous_costs[start_index] = (
            snap_weight * first_candidate["snap_distance_m"]
        )

        # Store decisions so we can reconstruct the sequence
        back_pointers = []

        # Move through the remaining contour positions
        for i in range(1, sample_count):

            current_layer = candidate_layers[i]

            transition_matrix = transition_matrices[i - 1]

            current_costs = np.full(
                len(current_layer),
                np.inf
            )

            current_parents = np.full(
                len(current_layer),
                -1,
                dtype=int
            )

            for j, candidate in enumerate(current_layer):

                # Consider every candidate from the previous position
                possible_costs = (
                    previous_costs
                    + transition_matrix[:, j]
                    + snap_weight * candidate["snap_distance_m"]
                )

                best_previous = int(
                    np.argmin(possible_costs)
                )

                current_costs[j] = possible_costs[best_previous]

                current_parents[j] = best_previous

            back_pointers.append(current_parents)

            previous_costs = current_costs

        # Close the loop by connecting the final point
        # back to the starting candidate.
        closing_costs = (
            previous_costs
            + transition_matrices[-1][:, start_index]
        )

        final_index = int(
            np.argmin(closing_costs)
        )

        total_cost = float(
            closing_costs[final_index]
        )

        if not math.isfinite(total_cost):
            continue

        # Reconstruct the selected candidate sequence
        selected_indices = [None] * sample_count

        selected_indices[-1] = final_index

        for i in range(sample_count - 1, 0, -1):

            selected_indices[i - 1] = (
                back_pointers[i - 1][selected_indices[i]]
            )

        if selected_indices[0] != start_index:
            raise RuntimeError("Candidate reconstruction failed.")

        if total_cost < best_total_cost:

            best_total_cost = total_cost

            best_sequence = [
                candidate_layers[i][selected_indices[i]]
                for i in range(sample_count)
            ]

    if best_sequence is None:
        blocked_intervals = [
            index
            for index, matrix in enumerate(transition_matrices)
            if not np.isfinite(matrix).any()
        ]

        if blocked_intervals:
            interval_text = ", ".join(
                str(index) for index in blocked_intervals[:10]
            )
            detail = (
                "No street connection exists between contour intervals "
                f"{interval_text}"
                + ("..." if len(blocked_intervals) > 10 else ".")
            )
        else:
            detail = (
                "The available transitions do not form a closed cycle. "
                "Try a different placement or a larger snap distance."
            )

        raise ValueError(
            "No continuous closed route could be found. " + detail
        )

    return best_sequence, best_total_cost


# ============================================================
# 6. RECONSTRUCT THE COMPLETE STREET ROUTE
# ============================================================

def reconstruct_route(G, selected_candidates):
    """
    Connect the chosen candidate nodes using shortest paths.
    """

    selected_nodes = [
        candidate["node"]
        for candidate in selected_candidates
    ]

    route = []

    sample_count = len(selected_nodes)

    for i in range(sample_count):

        source = selected_nodes[i]

        target = selected_nodes[(i + 1) % sample_count]

        # Find the actual street path between selected nodes
        segment = nx.shortest_path(
            G,
            source=source,
            target=target,
            weight="length",
            method="dijkstra"
        )

        if not route:
            route.extend(segment)
        else:
            route.extend(segment[1:])

    return route


# ============================================================
# 7. CALCULATE ROUTE LENGTH
# ============================================================

def calculate_route_length(G, route):
    """Calculate the total length of all traversed graph edges."""

    total_length = 0.0

    for u, v in zip(route[:-1], route[1:]):

        edge_data = G.get_edge_data(u, v)

        if edge_data is None:
            raise ValueError(
                f"No edge exists between {u} and {v}."
            )

        # For parallel edges, select the shortest one
        shortest_edge = min(
            edge_data.values(),
            key=lambda data: float(data.get("length", float("inf")))
        )

        total_length += float(shortest_edge["length"])

    return total_length


# ============================================================
# 8. EXTRACT THE ACTUAL ROUTE GEOMETRY
# ============================================================

def get_edge_coordinates(G, u, v):
    """
    Get the coordinates describing an edge.

    If no geometry exists, use its endpoint coordinates.
    """

    edge_data = G.get_edge_data(u, v)

    if edge_data is None:
        raise ValueError(f"Missing edge: {u} -> {v}")

    attributes = min(
        edge_data.values(),
        key=lambda data: float(data.get("length", float("inf")))
    )

    geometry = attributes.get("geometry")

    u_xy = (float(G.nodes[u]["x"]), float(G.nodes[u]["y"]))
    v_xy = (float(G.nodes[v]["x"]), float(G.nodes[v]["y"]))

    if isinstance(geometry, LineString):

        coordinates = list(geometry.coords)

        # Ensure the geometry follows the direction u -> v
        forward_error = (
            math.dist(coordinates[0], u_xy)
            + math.dist(coordinates[-1], v_xy)
        )

        reverse_error = (
            math.dist(coordinates[-1], u_xy)
            + math.dist(coordinates[0], v_xy)
        )

        if reverse_error < forward_error:
            coordinates.reverse()

        return [
            (float(x), float(y))
            for x, y in coordinates
        ]

    return [u_xy, v_xy]


def create_route_geometry(G, route):
    """Create a continuous LineString representing the route."""

    coordinates = []

    for u, v in zip(route[:-1], route[1:]):

        segment = get_edge_coordinates(G, u, v)

        if coordinates:
            segment = segment[1:]

        coordinates.extend(segment)

    # Remove consecutive duplicate coordinates
    cleaned_coordinates = []

    for coordinate in coordinates:

        if (
            not cleaned_coordinates
            or coordinate != cleaned_coordinates[-1]
        ):
            cleaned_coordinates.append(coordinate)

    if len(cleaned_coordinates) < 2:
        raise ValueError("The generated route has insufficient geometry.")

    return LineString(cleaned_coordinates)


# ============================================================
# 9. MEASURE HOW WELL THE ROUTE MATCHES THE CONTOUR
# ============================================================

def sample_line(line, spacing_m=20):
    """Sample points along a geometric line."""

    if line.length <= 0:
        return []

    count = max(2, math.ceil(line.length / spacing_m))

    if line.is_ring:
        distances = np.linspace(
            0,
            line.length,
            count,
            endpoint=False
        )
    else:
        distances = np.linspace(
            0,
            line.length,
            count + 1
        )

    return [
        line.interpolate(float(distance))
        for distance in distances
    ]


def evaluate_route(target_line, route_line, spacing_m=20):
    """
    Compare the target contour and actual street route
    using a symmetric geometric distance measurement.
    """

    # Sample the target and actual route
    target_samples = sample_line(target_line, spacing_m)
    route_samples = sample_line(route_line, spacing_m)

    # Measure target points against the generated route
    target_distances = np.array([
        point.distance(route_line)
        for point in target_samples
    ])

    # Measure actual route points against the target
    route_distances = np.array([
        point.distance(target_line)
        for point in route_samples
    ])

    target_mean = float(np.mean(target_distances))
    route_mean = float(np.mean(route_distances))

    target_p90 = float(np.percentile(target_distances, 90))
    route_p90 = float(np.percentile(route_distances, 90))

    target_coverage = float(
        np.mean(target_distances <= 30)
    )

    route_coverage = float(
        np.mean(route_distances <= 30)
    )

    # Symmetric shape-matching score
    shape_score = (
        0.5 * (target_mean + route_mean)
        + 0.5 * max(target_p90, route_p90)
    )

    return {
        "shape_score_m": shape_score,
        "target_to_route_mean_m": target_mean,
        "route_to_target_mean_m": route_mean,
        "target_to_route_p90_m": target_p90,
        "route_to_target_p90_m": route_p90,
        "target_coverage_within_30m": target_coverage,
        "route_coverage_within_30m": route_coverage
    }


# ============================================================
# 10. VISUALIZE THE ROUTE AND TARGET
# ============================================================

def display_route(
    G,
    target_line,
    route_line,
    selected_candidates,
    output_file,
    show_target=True,
    show_selected_nodes=True
):
    """
    Display and save the generated route.

    show_target:
        Whether to display the original desired contour.

    show_selected_nodes:
        Whether to display the selected street nodes.
    """

    fig, ax = ox.plot_graph(
        G,
        node_size=0,
        edge_color="gray",
        edge_linewidth=0.7,
        bgcolor="white",
        show=False,
        close=False
    )

    # Display the original target contour if requested
    if show_target:

        target_coordinates = list(target_line.coords)

        ax.plot(
            [p[0] for p in target_coordinates],
            [p[1] for p in target_coordinates],
            color="red",
            linestyle="--",
            linewidth=2,
            zorder=5,
            label="Target contour"
        )

    # Always display the generated route
    route_coordinates = list(route_line.coords)

    ax.plot(
        [p[0] for p in route_coordinates],
        [p[1] for p in route_coordinates],
        color="blue",
        linewidth=2.5,
        zorder=6,
        label="Generated route"
    )

    # Display selected street nodes if requested
    if show_selected_nodes:

        ax.scatter(
            [c["x"] for c in selected_candidates],
            [c["y"] for c in selected_candidates],
            color="orange",
            edgecolors="black",
            linewidths=0.5,
            s=25,
            zorder=7,
            label="Selected street nodes"
        )

    # Set an appropriate title
    if show_target:
        ax.set_title("Target Contour vs. Generated Route")
    else:
        ax.set_title("Generated Running Route")

    ax.legend(loc="best")

    fig.text(
        0.01, 0.005,
        "Map data © OpenStreetMap contributors (ODbL) · openstreetmap.org/copyright",
        fontsize=8,
    )
    plt.tight_layout(rect=(0, 0.02, 1, 1))

    # Save the visualization
    fig.savefig(
        output_file,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)



# ============================================================
# 11. SAVE THE GENERATED ROUTE
# ============================================================

def save_route(
    G,
    route,
    route_line,
    metrics,
    selection_cost,
    output_file,
    routing_diagnostics=None,
):
    """Save the final route and evaluation data."""

    route_length = calculate_route_length(G, route)

    route_nodes = []

    for node in route:

        data = G.nodes[node]

        route_nodes.append({
            "node_id": str(node),
            "x": float(data["x"]),
            "y": float(data["y"])
        })

    route_coordinates = [
        [float(x), float(y)]
        for x, y in route_line.coords
    ]

    output_data = {
        "coordinate_system": str(G.graph["crs"]),
        "units": "meters",
        "route_length_m": route_length,
        "selection_cost": float(selection_cost),
        "metrics": metrics,
        "routing_diagnostics": routing_diagnostics or {},
        "route_nodes": route_nodes,
        "route_coordinates": route_coordinates
    }

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2)

    print("\nRoute saved to:", output_file)


# ============================================================
# 12. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate and rank routes for saved placement candidates."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Directory for this run's route_candidates folder and batch "
            "summary. If omitted, a new timestamped directory is created "
            "under route_runs/."
        ),
    )
    args = parser.parse_args()

    # ---------------- CONFIGURATION ----------------

    # Fewer anchors and node alternatives keep route search practical.
    ANCHOR_SPACING_M = 200
    CANDIDATE_COUNT = 4

    # This is the maximum permitted distance from a contour sample to a road.
    # Increase cautiously; large values can reduce shape fidelity.
    MAX_SNAP_DISTANCE_M = 300

    SNAP_WEIGHT = 3.0
    DETOUR_WEIGHT = 2.0
    EVALUATION_SPACING_M = 20
    MAX_CANDIDATES_TO_ROUTE = 5

    # Test the largest network components first. This covers the main walking
    # network and most substantial disconnected neighborhoods without
    # spending time building indexes for tiny isolated graph fragments.
    MAX_COMPONENTS_TO_CHECK = 100

    # ------------------------------------------------

    folder = Path(__file__).resolve().parent
    if args.output_dir is None:
        runs_folder = folder / "route_runs"
        runs_folder.mkdir(parents=True, exist_ok=True)
        output_base = runs_folder / datetime.now().strftime(
            "run_%Y%m%d_%H%M%S_%f"
        )
    else:
        output_base = args.output_dir.expanduser()
        if not output_base.is_absolute():
            output_base = folder / output_base
        output_base = output_base.resolve()

    output_base.mkdir(parents=True, exist_ok=False if not args.output_dir else True)
    output_folder = output_base / "route_candidates"
    summary_file = output_base / "route_batch_summary.json"
    if output_folder.exists() or summary_file.exists():
        raise FileExistsError(
            "This output directory already contains route-generation results. "
            "Choose a new --output-dir so existing results are not overwritten: "
            f"{output_base}"
        )
    output_folder.mkdir(parents=True, exist_ok=False)

    placement_candidates, original_graph = load_route_inputs()

    # Walking is not meaningfully restricted by vehicle one-way rules. Convert
    # to an undirected view so a footpath represented in one direction in OSM
    # does not make a valid walking loop impossible. A view avoids copying the
    # large GraphML network in memory.
    if original_graph.is_directed():
        routing_graph = original_graph.to_undirected(as_view=True)
        print("Routing graph: undirected pedestrian view")
    else:
        routing_graph = original_graph
        print("Routing graph: already undirected")

    connected_components = sorted(
        nx.connected_components(routing_graph),
        key=len,
        reverse=True,
    )

    print("Connected components in walking network:", len(connected_components))
    if connected_components:
        print("Largest component nodes:", f"{len(connected_components[0]):,}")

    placement_candidates = placement_candidates[:MAX_CANDIDATES_TO_ROUTE]

    print("\n" + "=" * 50)
    print("ROUTE GENERATION")
    print("=" * 50)
    print("Placement candidates to process:", len(placement_candidates))
    print("Graph nodes:", f"{len(original_graph.nodes):,}")
    print("Graph edges:", f"{len(original_graph.edges):,}")
    print("Anchor spacing:", ANCHOR_SPACING_M, "m")
    print("Street-node alternatives per anchor:", CANDIDATE_COUNT)
    print("Maximum contour-to-road snap:", MAX_SNAP_DISTANCE_M, "m")

    batch_results = []

    for candidate in placement_candidates:
        rank = candidate["rank"]
        placement = candidate["placement"]
        paths = candidate["paths"]

        print("\n" + "=" * 50)
        print(f"PROCESSING PLACEMENT #{rank}")
        print("=" * 50)
        print("Placement score:", round(placement["score_m"], 2))
        print("Image width:", placement["width_m"], "meters")
        print("Rotation:", placement["rotation_degrees"])

        try:
            # Step 1: Build and sample this placement's target contour.
            target_line = create_target_line(paths)
            print("Target perimeter:", round(target_line.length, 2), "meters")

            sample_points, actual_spacing = sample_contour(
                target_line,
                spacing_m=ANCHOR_SPACING_M,
            )
            print("Anchor points:", len(sample_points))

            # Step 2: Keep all anchors on one connected pedestrian component.
            component_graph, component_diagnostics = (
                select_best_connected_component(
                    routing_graph,
                    sample_points,
                    max_snap_distance_m=MAX_SNAP_DISTANCE_M,
                    components=connected_components,
                    max_components_to_check=MAX_COMPONENTS_TO_CHECK,
                )
            )

            # Step 3: Find several nearby nodes, now guaranteed to belong to
            # the same connected component.
            candidate_layers, nearest_distances = find_candidate_nodes(
                component_graph,
                sample_points,
                candidate_count=CANDIDATE_COUNT,
                max_snap_distance_m=MAX_SNAP_DISTANCE_M,
            )

            print(
                "Average snapping distance:",
                round(float(np.mean(nearest_distances)), 2),
                "meters",
            )

            # Step 4: Calculate possible road connections.
            transition_matrices = build_transition_costs(
                component_graph,
                candidate_layers,
                actual_spacing,
                detour_weight=DETOUR_WEIGHT,
            )

            # Step 5: Select a low-cost closed sequence of street nodes.
            selected_candidates, selection_cost = optimize_node_sequence(
                candidate_layers,
                transition_matrices,
                snap_weight=SNAP_WEIGHT,
            )

            # Step 6: Reconstruct the actual street path.
            route = reconstruct_route(component_graph, selected_candidates)
            route_line = create_route_geometry(component_graph, route)
            route_length = calculate_route_length(component_graph, route)

            # Step 7: Evaluate how closely the route follows the target.
            metrics = evaluate_route(
                target_line,
                route_line,
                spacing_m=EVALUATION_SPACING_M,
            )

            route_file = output_folder / f"route_{rank:02d}.json"
            overlay_file = output_folder / f"route_{rank:02d}_overlay.png"
            route_only_file = output_folder / f"route_{rank:02d}_route_only.png"

            save_route(
                component_graph,
                route,
                route_line,
                metrics,
                selection_cost,
                route_file,
                routing_diagnostics=component_diagnostics,
            )

            # Plot against the original graph so the context remains visible.
            display_route(
                original_graph,
                target_line,
                route_line,
                selected_candidates,
                overlay_file,
                show_target=True,
                show_selected_nodes=True,
            )
            display_route(
                original_graph,
                target_line,
                route_line,
                selected_candidates,
                route_only_file,
                show_target=False,
                show_selected_nodes=False,
            )

            result = {
                "rank": rank,
                "status": "success",
                "placement_score": placement["score_m"],
                "width_m": placement["width_m"],
                "rotation_degrees": placement["rotation_degrees"],
                "route_length_m": route_length,
                "shape_score_m": metrics["shape_score_m"],
                "target_coverage": metrics["target_coverage_within_30m"],
                "route_coverage": metrics["route_coverage_within_30m"],
                "routing_diagnostics": component_diagnostics,
                "route_file": route_file.name,
                "overlay_file": overlay_file.name,
                "route_only_file": route_only_file.name,
            }
            batch_results.append(result)

            print("\nROUTE RESULTS")
            print("Running distance:", round(route_length / 1000, 2), "km")
            print("Shape score:", round(metrics["shape_score_m"], 2), "meters")
            print(
                "Target coverage:",
                round(metrics["target_coverage_within_30m"] * 100, 1),
                "%",
            )
            print("Visualization:", overlay_file.name)

        except Exception as error:
            # A failed placement must not prevent the remaining placements
            # from being tested. Save the specific reason in the batch report.
            print(f"\nPlacement #{rank} failed: {error}")
            batch_results.append({
                "rank": rank,
                "status": "failed",
                "error": str(error),
            })

    successful_results = [
        result for result in batch_results if result["status"] == "success"
    ]
    successful_results.sort(key=lambda result: result["shape_score_m"])

    summary = {
        "total_candidates": len(placement_candidates),
        "successful_routes": len(successful_results),
        "failed_routes": len(batch_results) - len(successful_results),
        "routing_settings": {
            "anchor_spacing_m": ANCHOR_SPACING_M,
            "candidate_count": CANDIDATE_COUNT,
            "max_snap_distance_m": MAX_SNAP_DISTANCE_M,
            "max_candidates_to_route": MAX_CANDIDATES_TO_ROUTE,
            "routing_graph": "undirected pedestrian network",
        },
        "results": batch_results,
        "ranked_successful_routes": successful_results,
    }

    with summary_file.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 50)
    print("FINAL ROUTE RANKING")
    print("=" * 50)

    for position, result in enumerate(successful_results, start=1):
        print(f"\n#{position} (Placement #{result['rank']})")
        print("Shape score:", round(result["shape_score_m"], 2))
        print("Distance:", round(result["route_length_m"] / 1000, 2), "km")
        print("Target coverage:", round(result["target_coverage"] * 100, 1), "%")
        print("Image:", result["route_only_file"])

    print("\nSuccessful routes:", len(successful_results))
    print("Failed routes:", len(batch_results) - len(successful_results))
    print("Summary saved to:", summary_file)
    print("\nRoute generation complete!")
