# Image-to-Street Route Generator

Turn an image outline into a walking route that follows real streets. The project uses OpenStreetMap data to find a good place for the outline, then builds and ranks possible routes.

This is an experimental project, not a navigation app. The routes are approximations, so check the streets and conditions before using one.

## What you need

- Python 3.11 or 3.12 is recommended.
- An internet connection is needed to download street data.
- The required Python packages are listed in `requirements.txt`.

## Set up

Open a terminal in the project folder and create a virtual environment.

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

The easiest way to use the project is through the master script:

```bash
python master.py
```

It will ask you for an image, a map location, and the distance to download around that location. During image processing, you can preview the outline and adjust its grayscale threshold. Choose **Y** to accept it, **N** to try another threshold, or **Q** to cancel.

You can also provide the main inputs in one command:

```bash
python master.py --image path/to/outline.png --address "College Park, MD, USA" --distance 10000
```

To start the threshold review at a particular value, add `--threshold 220`. To skip the preview and use that value as-is, add `--no-threshold-review`.

`master_script.py` and `run_pipeline.py` are included as alternate entry points; `master.py` contains the main implementation.

## Reuse previous work

You don't have to repeat every stage when you're experimenting:

- `--reuse-contours` keeps the previously processed image.
- `--reuse-map` keeps the downloaded street network.
- `--reuse-placements` keeps the previous placement search. It must be used together with both options above.

For example, to try route generation again using the same image, map, and placements:

```bash
python master.py --reuse-contours --reuse-map --reuse-placements
```

Run a new placement search whenever you change the image or map. Otherwise, the saved placements won't match your new inputs.

## Where results go

Each run gets its own timestamped folder inside `route_runs/`. You'll find the generated route images and data, a summary of successful and failed candidates, and a `pipeline_run.json` file recording the inputs used. Older runs are kept, so you can compare results without overwriting your previous work.

## The individual stages

The master script runs these stages for you. You can also run them separately when debugging or experimenting:

- `image_processing.py` turns an image into a simplified outline.
- `download_map.py` downloads and prepares the walking network.
- `best_placement.py` searches for promising positions and rotations of the outline.
- `route_building.py` tries to build walking routes from those placements.
- `coordinate_matching.py` is an optional manual placement tool.

The route-building settings are near the bottom of `route_building.py`. Larger `ANCHOR_SPACING_M` values usually make route generation faster, but can make the route follow the outline less closely.

## A note about map downloads

The downloader allows up to 10 minutes for a request and retries some temporary server errors. If the public Overpass server is busy, it waits before trying again. A longer timeout cannot make a busy server accept a request, so try again later or download a smaller area if it continues to fail.

## Current limitations

- Route generation currently supports one closed outline. Multiple separate outlines and open paths are not supported.
- A placement can fail when no connected part of the street network reaches the whole outline.
- Routes may take detours or retrace streets. A close image match doesn't always produce a good route, so review the map and route statistics before choosing one.
- The output is not turn-by-turn navigation and does not account for live closures or every on-the-ground safety concern.

## OpenStreetMap credit

Street data and map images use OpenStreetMap. When you share maps or results, credit **© OpenStreetMap contributors** and link to the [OpenStreetMap copyright page](https://www.openstreetmap.org/copyright). The data is available under the Open Database License (ODbL).
