
import json
import math
from pathlib import Path

import osmnx as ox
import matplotlib.pyplot as plt


def load_project_data():
    """Load the contour JSON and projected street network."""

    folder = Path(__file__).resolve().parent

    contour_file = folder / "contour_paths.json"
    graph_file = folder / "walking_network_projected.graphml"

    if not contour_file.exists():
        raise FileNotFoundError(f"Missing file: {contour_file}")

    if not graph_file.exists():
        raise FileNotFoundError(f"Missing file: {graph_file}")

    with open(contour_file, "r", encoding="utf-8") as file:
        contour_data = json.load(file)

    G = ox.load_graphml(filepath=graph_file)

    if not ox.projection.is_projected(G.graph["crs"]):
        raise ValueError("The graph must use projected coordinates.")

    return contour_data, G


def get_map_center(G):
    """Find the center of the graph's bounding box."""

    x_coordinates = [
        data["x"] for node, data in G.nodes(data=True)
    ]

    y_coordinates = [
        data["y"] for node, data in G.nodes(data=True)
    ]

    if not x_coordinates or not y_coordinates:
        raise ValueError("The graph contains no nodes.")

    center_x = (min(x_coordinates) + max(x_coordinates)) / 2
    center_y = (min(y_coordinates) + max(y_coordinates)) / 2

    return center_x, center_y


def transform_paths(
    paths,
    image_width,
    image_height,
    center_x,
    center_y,
    target_width_m,
    rotation_degrees=0
):
    """Convert normalized image coordinates into map coordinates."""

    if image_width <= 1 or image_height <= 1:
        raise ValueError("Image dimensions must be greater than 1.")

    if target_width_m <= 0:
        raise ValueError("Target width must be positive.")

    target_height_m = (
        target_width_m * image_height / image_width
    )

    angle = math.radians(rotation_degrees)

    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)

    transformed_paths = []

    for path in paths:

        transformed_points = []

        for normalized_x, normalized_y in path["points"]:

            # Scale
            local_x = (normalized_x - 0.5) * target_width_m
            local_y = (0.5 - normalized_y) * target_height_m

            # Rotate
            rotated_x = (
                local_x * cos_angle
                - local_y * sin_angle
            )

            rotated_y = (
                local_x * sin_angle
                + local_y * cos_angle
            )

            # Translate
            map_x = center_x + rotated_x
            map_y = center_y + rotated_y

            transformed_points.append([map_x, map_y])

        transformed_paths.append({
            "closed": path["closed"],
            "points": transformed_points
        })

    return transformed_paths


def display_overlay(G, paths):
    """Display image contours over the street network."""

    fig, ax = ox.plot_graph(
        G,
        node_size=0,
        edge_color="gray",
        edge_linewidth=0.8,
        bgcolor="white",
        show=False,
        close=False
    )

    for path in paths:

        points = path["points"]

        if len(points) < 2:
            continue

        x_coordinates = [point[0] for point in points]
        y_coordinates = [point[1] for point in points]

        if path["closed"]:
            x_coordinates.append(x_coordinates[0])
            y_coordinates.append(y_coordinates[0])

        ax.plot(
            x_coordinates,
            y_coordinates,
            color="red",
            linewidth=2.5,
            zorder=5
        )

    ax.set_title("Image Contour Over Street Network")

    fig.text(
        0.01, 0.005,
        "Map data © OpenStreetMap contributors (ODbL) · openstreetmap.org/copyright",
        fontsize=8,
    )
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    plt.show()


def save_transformed_paths(paths, G, output_file):
    """Save transformed coordinates to JSON."""

    output_data = {
        "coordinate_system": str(G.graph["crs"]),
        "units": "meters",
        "paths": paths
    }

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2)

    print("Transformed coordinates saved to:", output_file)


if __name__ == "__main__":

    # CONFIGURATION: Experiment with these values!

    TARGET_WIDTH_M = 400
    ROTATION_DEGREES = 0

    MOVE_EAST_M = 50
    MOVE_NORTH_M = 100

    # Load the image contours and geographic graph
    contour_data, G = load_project_data()

    # Find the center of the map
    center_x, center_y = get_map_center(G)

    # Adjust the drawing's position
    center_x += MOVE_EAST_M
    center_y += MOVE_NORTH_M

    # Transform the contours
    paths = transform_paths(
        contour_data["paths"],
        contour_data["image_width"],
        contour_data["image_height"],
        center_x,
        center_y,
        TARGET_WIDTH_M,
        ROTATION_DEGREES
    )

    # Display the result
    display_overlay(G, paths)

    # Save the transformed coordinates
    folder = Path(__file__).resolve().parent

    save_transformed_paths(
        paths,
        G,
        folder / "placed_contours.json"
    )

    print("Number of paths:", len(paths))
    print("Target width:", TARGET_WIDTH_M, "meters")
    print("Rotation:", ROTATION_DEGREES, "degrees")

