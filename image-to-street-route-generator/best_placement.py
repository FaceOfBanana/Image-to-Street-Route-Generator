
import json
import math
from pathlib import Path

import numpy as np
import osmnx as ox
import matplotlib.pyplot as plt

from shapely import STRtree
from shapely.geometry import Point, LineString

from coordinate_matching import transform_paths


# ============================================================
# 1. LOAD THE PROJECT DATA
# ============================================================

def load_project_data():
    """Load the image contours and projected street graph."""

    folder = Path(__file__).resolve().parent

    contour_file = folder / "contour_paths.json"
    graph_file = folder / "walking_network_projected.graphml"

    if not contour_file.exists():
        raise FileNotFoundError(f"Missing: {contour_file}")

    if not graph_file.exists():
        raise FileNotFoundError(f"Missing: {graph_file}")

    with open(contour_file, "r", encoding="utf-8") as file:
        contour_data = json.load(file)

    G = ox.load_graphml(filepath=graph_file)

    if not ox.projection.is_projected(G.graph["crs"]):
        raise ValueError("Street graph must use projected coordinates.")

    if not contour_data["paths"]:
        raise ValueError("No contours found in the image data.")

    return contour_data, G


# ============================================================
# 2. BUILD A SEARCHABLE STREET INDEX
# ============================================================

def build_road_index(G):
    """
    Extract street geometries and build a Shapely spatial index.
    """

    edges = ox.convert.graph_to_gdfs(
        G,
        nodes=False,
        edges=True,
        fill_edge_geometry=True
    )

    road_geometries = [
        geom
        for geom in edges.geometry
        if (
            geom is not None
            and not geom.is_empty
            and geom.geom_type in ("LineString", "MultiLineString")
        )
    ]

    if not road_geometries:
        raise ValueError("No usable street geometries found.")

    # Build a spatial index for nearest-street searches
    road_tree = STRtree(road_geometries)

    # Geographic bounds in projected meters
    min_x, min_y, max_x, max_y = edges.total_bounds

    bounds = (
        float(min_x),
        float(min_y),
        float(max_x),
        float(max_y)
    )

    print("\nMAP INFORMATION")
    print("Street geometries:", len(road_geometries))
    print("Map width:", round(max_x - min_x, 1), "meters")
    print("Map height:", round(max_y - min_y, 1), "meters")

    return road_tree, road_geometries, bounds


# ============================================================
# 3. SAMPLE POINTS ALONG THE IMAGE CONTOURS
# ============================================================

def sample_contours(paths, spacing_m=20, tangent_window_m=5):
    """
    Generate evenly spaced contour points and their directions.

    Returns:
        sample_points: List of (x, y) coordinates.
        tangents: Direction vectors at those coordinates.
    """

    sample_points = []
    tangents = []

    for path in paths:

        coordinates = [
            tuple(point) for point in path["points"]
        ]

        if len(coordinates) < 2:
            continue

        closed = path["closed"]

        # Ensure a closed line connects back to its beginning
        if closed and coordinates[0] != coordinates[-1]:
            coordinates.append(coordinates[0])

        line = LineString(coordinates)

        length = line.length

        if length <= 0:
            continue

        # Determine the number and location of samples
        if closed:
            count = max(3, math.ceil(length / spacing_m))

            distances = np.arange(count) * length / count

        else:
            count = max(1, math.ceil(length / spacing_m))

            distances = np.linspace(0, length, count + 1)

        for distance in distances:

            # Find the actual point along the contour
            point = line.interpolate(float(distance))

            # Find nearby points to estimate the contour direction
            if closed:

                before_distance = (
                    distance - tangent_window_m
                ) % length

                after_distance = (
                    distance + tangent_window_m
                ) % length

            else:

                before_distance = max(
                    0, distance - tangent_window_m
                )

                after_distance = min(
                    length, distance + tangent_window_m
                )

            before = line.interpolate(float(before_distance))
            after = line.interpolate(float(after_distance))

            dx = after.x - before.x
            dy = after.y - before.y

            magnitude = math.hypot(dx, dy)

            if magnitude == 0:
                continue

            # Normalize the direction vector
            tangent_x = dx / magnitude
            tangent_y = dy / magnitude

            sample_points.append((point.x, point.y))

            tangents.append((tangent_x, tangent_y))

    return sample_points, np.asarray(tangents, dtype=float)


# ============================================================
# 4. FIND THE LOCAL DIRECTION OF A STREET
# ============================================================

def get_road_direction(geometry, point, window_m=5):
    """
    Estimate the direction of a street near a given point.
    """

    # Handle streets represented by multiple LineStrings
    if geometry.geom_type == "MultiLineString":

        parts = list(geometry.geoms)

        if not parts:
            return None

        geometry = min(
            parts,
            key=lambda part: part.distance(point)
        )

    if geometry.geom_type != "LineString":
        return None

    if geometry.length == 0:
        return None

    # Find where the sample point projects onto the street
    distance_along = geometry.project(point)

    before = geometry.interpolate(
        max(0, distance_along - window_m)
    )

    after = geometry.interpolate(
        min(geometry.length, distance_along + window_m)
    )

    dx = after.x - before.x
    dy = after.y - before.y

    magnitude = math.hypot(dx, dy)

    if magnitude == 0:
        return None

    return np.array(
        [dx / magnitude, dy / magnitude]
    )


# ============================================================
# 5. SCORE A SINGLE PLACEMENT
# ============================================================

def evaluate_placement(
    contour_data,
    road_tree,
    road_geometries,
    center_x,
    center_y,
    width_m,
    rotation_degrees,
    spacing_m=20,
    coverage_tolerance_m=30,
    direction_weight_m=20
):
    """
    Calculate how well an image placement matches the street network.
    """

    # Transform the image onto the map
    transformed_paths = transform_paths(
        contour_data["paths"],
        contour_data["image_width"],
        contour_data["image_height"],
        center_x,
        center_y,
        width_m,
        rotation_degrees
    )

    # Sample the transformed outlines
    samples, tangents = sample_contours(
        transformed_paths,
        spacing_m
    )

    if not samples:
        raise ValueError("No valid contour samples generated.")

    # Convert sample coordinates into Shapely Point objects
    sample_geometries = [
        Point(x, y) for x, y in samples
    ]

    # Query the nearest street to every sample point
    indices, distances = road_tree.query_nearest(
        sample_geometries,
        all_matches=False,
        return_distance=True
    )

    # STRtree returns both input-point and tree-geometry indices
    input_indices = indices[0].astype(int)
    road_indices = indices[1].astype(int)

    if len(input_indices) != len(samples):
        raise RuntimeError(
            "Could not find a nearest street for every sample."
        )

    # Restore the results to the original sample order
    distances_by_sample = np.empty(len(samples))
    roads_by_sample = np.empty(len(samples), dtype=int)

    distances_by_sample[input_indices] = distances
    roads_by_sample[input_indices] = road_indices

    # Calculate distance statistics
    mean_distance = float(np.mean(distances_by_sample))

    percentile_90 = float(
        np.percentile(distances_by_sample, 90)
    )

    coverage = float(
        np.mean(distances_by_sample <= coverage_tolerance_m)
    )

    # Compare the drawing direction with the nearest street direction
    alignment_scores = []

    for i, (sample, tangent) in enumerate(
        zip(samples, tangents)
    ):

        geometry = road_geometries[roads_by_sample[i]]

        road_direction = get_road_direction(
            geometry,
            Point(sample)
        )

        if road_direction is None:
            continue

        # Absolute value means opposite travel directions
        # are still considered geometrically aligned.
        alignment = abs(
            float(np.dot(tangent, road_direction))
        )

        alignment_scores.append(
            min(1.0, max(0.0, alignment))
        )

    if alignment_scores:
        mean_alignment = float(np.mean(alignment_scores))
    else:
        mean_alignment = 0.5

    # An alignment of 1 means parallel.
    # An alignment of 0 means perpendicular.
    direction_error = 1.0 - mean_alignment

    direction_penalty = (
        direction_weight_m * direction_error
    )

    # Lower scores are better.
    score = (
        mean_distance
        + 0.5 * percentile_90
        + direction_penalty
    )

    return {
        "score_m": float(score),
        "mean_distance_m": mean_distance,
        "percentile_90_m": percentile_90,
        "coverage": coverage,
        "mean_alignment": mean_alignment,
        "direction_penalty_m": direction_penalty,
        "sample_count": len(samples),
        "center_x": float(center_x),
        "center_y": float(center_y),
        "width_m": float(width_m),
        "rotation_degrees": float(rotation_degrees)
    }


# ============================================================
# 6. DETERMINE WHERE THE IMAGE CAN FIT
# ============================================================

def relative_image_bounds(
    contour_data,
    width_m,
    rotation_degrees
):
    """
    Calculate the image's bounding box relative to its center.
    """

    relative_paths = transform_paths(
        contour_data["paths"],
        contour_data["image_width"],
        contour_data["image_height"],
        0,
        0,
        width_m,
        rotation_degrees
    )

    coordinates = [
        point
        for path in relative_paths
        for point in path["points"]
    ]

    if not coordinates:
        raise ValueError("The image contains no contour points.")

    x_values = [point[0] for point in coordinates]
    y_values = [point[1] for point in coordinates]

    return (
        min(x_values),
        min(y_values),
        max(x_values),
        max(y_values)
    )


def generate_axis_values(lower, upper, step):
    """Generate candidate center coordinates."""

    if lower > upper:
        return []

    values = list(
        np.arange(lower, upper + step * 0.5, step)
    )

    # Always include the midpoint
    values.append((lower + upper) / 2)

    return sorted(set(round(float(v), 2) for v in values))


def get_candidate_centers(
    contour_data,
    map_bounds,
    width_m,
    rotation_degrees,
    step_m
):
    """
    Generate valid centers where the complete image fits
    inside the geographic search area.
    """

    min_x, min_y, max_x, max_y = map_bounds

    image_min_x, image_min_y, image_max_x, image_max_y = (
        relative_image_bounds(
            contour_data,
            width_m,
            rotation_degrees
        )
    )

    # Calculate the allowed center-coordinate ranges
    lower_x = min_x - image_min_x
    upper_x = max_x - image_max_x

    lower_y = min_y - image_min_y
    upper_y = max_y - image_max_y

    x_centers = generate_axis_values(
        lower_x, upper_x, step_m
    )

    y_centers = generate_axis_values(
        lower_y, upper_y, step_m
    )

    return x_centers, y_centers


def placement_fits_map(
    contour_data,
    map_bounds,
    center_x,
    center_y,
    width_m,
    rotation_degrees
):
    """Check whether the transformed image fits within map bounds."""

    min_x, min_y, max_x, max_y = map_bounds

    image_min_x, image_min_y, image_max_x, image_max_y = (
        relative_image_bounds(
            contour_data,
            width_m,
            rotation_degrees
        )
    )

    return (
        center_x + image_min_x >= min_x
        and center_x + image_max_x <= max_x
        and center_y + image_min_y >= min_y
        and center_y + image_max_y <= max_y
    )


# ============================================================
# 7. COARSE SEARCH
# ============================================================

def coarse_search(
    contour_data,
    road_tree,
    road_geometries,
    map_bounds,
    widths_m,
    rotations_degrees,
    center_step_m=250,
    sample_spacing_m=25
):
    """
    Search a large area using relatively large increments.
    """

    results = []

    completed = 0

    print("\nSTARTING COARSE SEARCH")

    for width in widths_m:

        for rotation in rotations_degrees:

            x_centers, y_centers = get_candidate_centers(
                contour_data,
                map_bounds,
                width,
                rotation,
                center_step_m
            )

            for center_x in x_centers:

                for center_y in y_centers:

                    result = evaluate_placement(
                        contour_data,
                        road_tree,
                        road_geometries,
                        center_x,
                        center_y,
                        width,
                        rotation,
                        spacing_m=sample_spacing_m
                    )

                    results.append(result)

                    completed += 1

                    if completed % 100 == 0:
                        print(
                            f"Coarse tests completed: {completed}"
                        )

    results.sort(key=lambda item: item["score_m"])

    print("Total coarse placements:", completed)

    return results


# ============================================================
# 8. FINE SEARCH
# ============================================================

def fine_search(
    contour_data,
    road_tree,
    road_geometries,
    map_bounds,
    coarse_results,
    top_k=5
):
    """
    Search around the best coarse placements
    using smaller adjustments.
    """

    results = []

    seen = set()

    # Examine the best coarse candidates
    for base in coarse_results[:top_k]:

        # Try slightly different image sizes
        widths = [
            base["width_m"] - 100,
            base["width_m"],
            base["width_m"] + 100
        ]

        # Try smaller rotation adjustments
        rotations = [
            (base["rotation_degrees"] - 10) % 360,
            base["rotation_degrees"],
            (base["rotation_degrees"] + 10) % 360
        ]

        # Try nearby geographic positions
        offsets = [-100, 0, 100]

        for width in widths:

            if width <= 100:
                continue

            for rotation in rotations:

                for dx in offsets:

                    for dy in offsets:

                        center_x = base["center_x"] + dx
                        center_y = base["center_y"] + dy

                        if not placement_fits_map(
                            contour_data,
                            map_bounds,
                            center_x,
                            center_y,
                            width,
                            rotation
                        ):
                            continue

                        key = (
                            round(center_x, 1),
                            round(center_y, 1),
                            round(width, 1),
                            round(rotation, 1)
                        )

                        if key in seen:
                            continue

                        seen.add(key)

                        result = evaluate_placement(
                            contour_data,
                            road_tree,
                            road_geometries,
                            center_x,
                            center_y,
                            width,
                            rotation,
                            spacing_m=10
                        )

                        results.append(result)

    results.sort(key=lambda item: item["score_m"])

    print("Fine placements evaluated:", len(results))

    return results


# ============================================================
# 9. DISPLAY THE BEST PLACEMENT
# ============================================================

def display_best_placement(
    G,
    paths,
    result,
    show_sample_points=True,
    sample_spacing_m=20
):
    """
    Display the winning contour over the street network,
    including its vertices and optional evaluation samples.
    """

    # Plot the street network
    fig, ax = ox.plot_graph(
        G,
        node_size=0,
        edge_color="gray",
        edge_linewidth=0.8,
        bgcolor="white",
        show=False,
        close=False
    )

    for index, path in enumerate(paths):

        points = path["points"]

        if len(points) < 2:
            continue

        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]

        # Close the contour
        if path["closed"]:
            x_values.append(x_values[0])
            y_values.append(y_values[0])

        # Draw the contour line
        ax.plot(
            x_values,
            y_values,
            color="red",
            linewidth=2,
            zorder=5,
            label="Contour outline" if index == 0 else None
        )

        # Draw the actual contour vertices
        ax.scatter(
            [point[0] for point in points],
            [point[1] for point in points],
            color="blue",
            edgecolors="white",
            linewidths=0.8,
            s=35,
            zorder=6,
            label="Contour vertices" if index == 0 else None
        )

        # Highlight the starting vertex
        ax.scatter(
            points[0][0],
            points[0][1],
            color="green",
            edgecolors="white",
            linewidths=1,
            marker="*",
            s=130,
            zorder=7,
            label="Starting vertex" if index == 0 else None
        )

    # Optionally display the additional points used for scoring
    if show_sample_points:

        samples, _ = sample_contours(
            paths,
            spacing_m=sample_spacing_m
        )

        if samples:
            sample_x = [point[0] for point in samples]
            sample_y = [point[1] for point in samples]

            ax.scatter(
                sample_x,
                sample_y,
                color="orange",
                edgecolors="black",
                linewidths=0.3,
                s=12,
                zorder=4,
                label="Evaluation samples"
            )

    ax.set_title(
        f"Best Placement | Score: {result['score_m']:.2f}"
    )

    ax.legend(loc="best")

    fig.text(
        0.01, 0.005,
        "Map data © OpenStreetMap contributors (ODbL) · openstreetmap.org/copyright",
        fontsize=8,
    )
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    plt.show()


# ============================================================
# 10. SAVE THE BEST RESULT
# ============================================================

def save_best_placement(G, best_result, paths, output_file):
    """Save the winning placement in JSON format."""

    output_data = {
        "coordinate_system": str(G.graph["crs"]),
        "units": "meters",
        "placement": best_result,
        "paths": paths
    }

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2)

    print("\nBest placement saved to:", output_file)

def select_diverse_placements(
    results,
    top_k=20,
    min_center_distance_m=250,
    min_width_difference_m=150,
    min_rotation_difference_deg=15
):
    """
    Select the highest-scoring placements while avoiding
    nearly identical positions, sizes, and rotations.
    """

    selected = []

    # Examine placements from best score to worst
    sorted_results = sorted(
        results,
        key=lambda result: result["score_m"]
    )

    for candidate in sorted_results:

        is_duplicate = False

        for existing in selected:

            # Geographic distance between the two centers
            center_distance = math.hypot(
                candidate["center_x"] - existing["center_x"],
                candidate["center_y"] - existing["center_y"]
            )

            # Difference in image sizes
            width_difference = abs(
                candidate["width_m"] - existing["width_m"]
            )

            # Account for rotation wrapping (e.g. 350 and 10 = 20 degrees)
            rotation_difference = abs(
                (
                    candidate["rotation_degrees"]
                    - existing["rotation_degrees"]
                    + 180
                ) % 360 - 180
            )

            # Reject candidates that are too similar
            if (
                center_distance < min_center_distance_m
                and width_difference < min_width_difference_m
                and rotation_difference < min_rotation_difference_deg
            ):
                is_duplicate = True
                break

        if not is_duplicate:
            selected.append(candidate)

        if len(selected) >= top_k:
            break

    return selected

def save_placement_candidates(
    G,
    contour_data,
    candidates,
    output_file
):
    """
    Save multiple placement candidates and their transformed contours.
    """

    output_candidates = []

    for rank, candidate in enumerate(candidates, start=1):

        # Transform the original contour using this candidate's settings
        paths = transform_paths(
            contour_data["paths"],
            contour_data["image_width"],
            contour_data["image_height"],
            candidate["center_x"],
            candidate["center_y"],
            candidate["width_m"],
            candidate["rotation_degrees"]
        )

        output_candidates.append({
            "rank": rank,
            "placement": candidate,
            "paths": paths
        })

    output_data = {
        "coordinate_system": str(G.graph["crs"]),
        "units": "meters",
        "number_of_candidates": len(output_candidates),
        "candidates": output_candidates
    }

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2)

    print(
        f"\nSaved {len(output_candidates)} placement candidates "
        f"to: {output_file}"
    )



# ============================================================
# 11. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    # ---------------- CONFIGURATION ----------------

    WIDTHS_M = [6000]

    ROTATIONS_DEGREES = range(0, 360, 60)

    CENTER_STEP_M = 1000

    SAMPLE_SPACING_M = 25

    TOP_CANDIDATES_TO_REFINE = 5

    # -----------------------------------------------

    folder = Path(__file__).resolve().parent

    # Load the input data
    contour_data, G = load_project_data()

    # Build the street index
    road_tree, road_geometries, map_bounds = (
        build_road_index(G)
    )

    # Stage A: Coarse search
    coarse_results = coarse_search(
        contour_data,
        road_tree,
        road_geometries,
        map_bounds,
        WIDTHS_M,
        ROTATIONS_DEGREES,
        center_step_m=CENTER_STEP_M,
        sample_spacing_m=SAMPLE_SPACING_M
    )

    if not coarse_results:
        raise ValueError(
            "No valid placements found. "
            "Try downloading a larger map or using smaller widths."
        )

    print("\nBest coarse score:", round(
        coarse_results[0]["score_m"], 2
    ))

    # Stage B: Fine search
    fine_results = fine_search(
        contour_data,
        road_tree,
        road_geometries,
        map_bounds,
        coarse_results,
        top_k=TOP_CANDIDATES_TO_REFINE
    )

    # Combine coarse and fine results
    all_results = coarse_results + fine_results

    all_results.sort(
        key=lambda item: item["score_m"]
    )

    # Select the 20 best distinct placements
    top_candidates = select_diverse_placements(
        all_results,
        top_k=20,
        min_center_distance_m=250,
        min_width_difference_m=150,
        min_rotation_difference_deg=15
    )

    print("\nSELECTED PLACEMENTS")

    for candidate in top_candidates:

        print(
            f"Rank: {top_candidates.index(candidate) + 1} | "
            f"Score: {candidate['score_m']:.2f} | "
            f"Width: {candidate['width_m']}m | "
            f"Rotation: {candidate['rotation_degrees']} degrees"
        )

    # Save all selected placements
    save_placement_candidates(
        G,
        contour_data,
        top_candidates,
        folder / "placement_candidates.json"
    )

    # Also preserve the original best_placement.json
    # for compatibility with our earlier code.
    best = top_candidates[0]

    best_paths = transform_paths(
        contour_data["paths"],
        contour_data["image_width"],
        contour_data["image_height"],
        best["center_x"],
        best["center_y"],
        best["width_m"],
        best["rotation_degrees"]
    )

    save_best_placement(
        G,
        best,
        best_paths,
        folder / "best_placement.json"
    )

    # Display the highest-ranked candidate
    display_best_placement(
        G,
        best_paths,
        best
    )

    print("\nPlacement search complete!")


