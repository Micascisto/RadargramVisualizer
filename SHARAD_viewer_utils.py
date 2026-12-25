# SHARAD viewer v0.7
# Quickly put together by Stefano Nerozzi via extensive vibe-coding.
# Last edit: 24-Dec-2026

import asyncio
import re
import ipywidgets as widgets
import marstime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from datetime import datetime
from pathlib import Path
from astropy.time import Time
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image
from html import escape


RADAR_BASE = "https://pds-geosciences.wustl.edu/mro/mro-m-sharad-5-radargram-v2/mrosh_2101"
SIM_BASE = "https://pds-geosciences.wustl.edu/mro/urn-nasa-pds-mro_sharad_simulations/browse"
DATA_DIR = Path("sharad_data")
EXTRA_DIR = Path("extra_data")
FIGURES_DIR = Path("figures")
MARS_RADIUS_KM = 3389.5
SAMPLE_INTERVAL_US = 0.0375
LAT_COL, LON_COL, SZA_COL, PHASE_COL = 2, 3, 8, 9
BAR_X, DIST_Y, TWT_Y = 0.985, 0.035, 0.15
BOX = dict(facecolor="black", alpha=0.55, edgecolor="none", pad=2)
SIDE_CMAPS = {
    "right": LinearSegmentedColormap.from_list("black_red", ["black", "red"]),
    "left": LinearSegmentedColormap.from_list("black_blue", ["black", "blue"]),
}


def label_value(label, key):
    """Read one value from a PDS label."""
    match = re.search(rf"(?m)^\s*(?:/\*\s*)?{key}\s*=\s*([^*/\r\n]+)", label)
    return match.group(1).strip().split()[0].strip('"') if match else "Not found"


def open_array(path):
    """Open an image file and return its pixel data as a NumPy array, closing the handle immediately."""
    with Image.open(path) as im:
        return np.asarray(im)


def dataset_data(profile, dataset):
    """Return the browse image dictionary for the selected dataset."""
    return profile["browse"] if dataset == "PDS" else profile["extra"].get(dataset, {})


def brightness(image):
    """Convert an image to normalized float32 brightness (scale is found before casting)."""
    image = np.asarray(image)
    scale = np.iinfo(image.dtype).max if np.issubdtype(image.dtype, np.integer) else (1 if np.nanmax(image) <= 1 else 255)
    image = image.astype(np.float32, copy=False)
    if image.ndim == 3:
        image = image[..., :3] @ np.float32([0.2126, 0.7152, 0.0722])
    return image / scale


def download(url, path):
    """Download one file into the data directory using streaming chunks."""
    with requests.get(url, timeout=60, stream=True) as response:
        response.raise_for_status()
        with path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)


def load_profile(observation, redownload=False):
    """Load a SHARAD profile, geometry, and available simulation browse images."""
    observation = str(observation).strip()
    if not observation.isdigit() or len(observation) < 5:
        raise ValueError("Use an observation number with an orbit and 2-digit counter, e.g. 1294501.")

    orbit, counter = observation[:-2].zfill(6), observation[-2:]
    stem, folder = f"s_{orbit}{counter}", f"s_{orbit[:4]}xx"
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Download the radargram, label, geometry, and browse images.
    files, browse_paths = {}, {}
    for kind, extensions in {"rgram": ("img", "lbl"), "geom": ("tab", "lbl")}.items():
        for ext in extensions:
            filename = f"{stem}_{kind}.{ext}"
            files[DATA_DIR / filename] = f"{RADAR_BASE}/data/{kind}/{folder}/{filename}"
    for name in ("combined", "right", "left", "emap"):
        filename = f"{stem}_browse_{name}.tif"
        browse_paths[name] = DATA_DIR / filename
        files[DATA_DIR / filename] = f"{SIM_BASE}/{folder}/{stem}/{filename}"
    for path, url in files.items():
        if redownload or not path.is_file():
            download(url, path)
    browse = {name: open_array(path) for name, path in browse_paths.items()}

    # Read radar values and geometry-derived distance.
    label = (DATA_DIR / f"{stem}_rgram.lbl").read_text(errors="replace")
    m_rows = re.search(r"^\s*LINES\s*=\s*(\d+)", label, re.M)
    m_cols = re.search(r"^\s*LINE_SAMPLES\s*=\s*(\d+)", label, re.M)
    if not m_rows or not m_cols:
        raise ValueError(f"Missing LINES/LINE_SAMPLES in {stem}_rgram.lbl")
    rows, cols = int(m_rows.group(1)), int(m_cols.group(1))
    radar = np.fromfile(DATA_DIR / f"{stem}_rgram.img", dtype="<f4").reshape(rows, cols)
    geom = pd.read_csv(DATA_DIR / f"{stem}_geom.tab", header=None, skipinitialspace=True)
    lat = np.deg2rad(pd.to_numeric(geom[LAT_COL], errors="coerce").to_numpy())
    lon = np.deg2rad(pd.to_numeric(geom[LON_COL], errors="coerce").to_numpy())
    haversine = np.sin(np.diff(lat) / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2
    distance = np.r_[0, np.cumsum(2 * MARS_RADIUS_KM * np.arcsin(np.sqrt(haversine)))]

    # Load optional PNG browse sets from the extra data folder.
    extra = {}
    for path in EXTRA_DIR.glob(f"{stem}_browse_*.png"):
        match = re.fullmatch(rf"{re.escape(stem)}_browse_(combined|emap|left|right)_([^.]+)\.png", path.name)
        if match:
            kind, name = match.groups()
            extra.setdefault(name.upper(), {})[kind] = open_array(path)

    # Prepare display metadata and geometry traces.
    start_time = label_value(label, "START_TIME")
    if start_time == "Not found":
        raise ValueError(f"Missing START_TIME in {stem}_rgram.lbl")
    iso_time = start_time.rstrip("Z")
    jd_utc = Time(iso_time, scale="utc").jd
    mars_ls = marstime.Mars_Ls(marstime.j2000_offset_tt(marstime.julian_tt(jd_utc)))
    info = {
        "date": datetime.fromisoformat(iso_time).strftime("%d-%b-%Y"),
        "ls": f"{mars_ls:.1f}°",
        "chirp": label_value(label, "CHIRP_FREQUENCY_ENVELOPE"),
        "aperture": label_value(label, "SYNTHETIC_APERTURE_DURATION"),
        "doppler": label_value(label, "MULTILOOK_DOPPLER_BANDWIDTH"),
        "looks": label_value(label, "NUMBER_OF_LOOKS"),
        "window": label_value(label, "RANGE_COMPRESSION_WINDOW"),
    }

    return {
        "obs": observation,
        "label": label,
        "power_db": 10 * np.log10(np.maximum(radar, np.finfo(np.float32).tiny)),
        "distance": distance,
        "latitude": np.rad2deg(lat),
        "delay": np.arange(rows) * SAMPLE_INTERVAL_US,
        "browse": browse,
        "extra": extra,
        "sza": pd.to_numeric(geom.iloc[:, SZA_COL], errors="coerce").to_numpy(),
        "phase": pd.to_numeric(geom.iloc[:, PHASE_COL], errors="coerce").to_numpy(),
        "info": info,
    }


async def load_profile_form():
    """Show the profile form and return the loaded profile when submitted."""
    future = asyncio.get_running_loop().create_future()
    observation = widgets.Text(description="Profile:", continuous_update=False)
    redownload = widgets.Checkbox(value=False, description="Re-download files")
    button = widgets.Button(description="Load profile")
    output = widgets.Output()

    async def load(value, force):
        with output:
            print(f"Loading profile: {value!r}")
        try:
            profile = await asyncio.to_thread(load_profile, value, force)
        except Exception as exc:
            with output:
                print(f"Load failed: {exc}")
            button.disabled = False
            return
        if not future.done():
            future.set_result(profile)

    def on_click(_):
        button.disabled = True
        output.clear_output(wait=True)
        asyncio.ensure_future(load(observation.value, redownload.value))

    button.on_click(on_click)
    display(widgets.VBox([observation, redownload, button, output]))
    try:
        return await future
    finally:
        button.on_click(on_click, remove=True)


def nice_length(value):
    """Choose a 1, 2, 5, or 10-based scale-bar length."""
    power = 10 ** np.floor(np.log10(value))
    return max(n * power for n in (1, 2, 5, 10) if n * power <= value)


def draw_overlay(ax, profile, dataset, simulation, alpha, low, high, shift):
    """Draw the selected simulation overlay and return its artists for later removal."""
    data = dataset_data(profile, dataset)
    if not data:
        return []
    extent = [0, profile["distance"][-1], profile["delay"][-1] + shift * SAMPLE_INTERVAL_US, shift * SAMPLE_INTERVAL_US]

    if simulation == "right + left":
        norm = Normalize(vmin=low, vmax=high, clip=True)
        right, left = norm(brightness(data["right"])), norm(brightness(data["left"]))
        rgb = np.stack((right, np.zeros_like(right), left), axis=-1)
        artist = ax.imshow(rgb, extent=extent, aspect="auto", alpha=alpha)
    elif simulation == "combined" and dataset != "PDS":
        artist = ax.imshow(data["combined"], extent=extent, aspect="auto", alpha=alpha)
    else:
        artist = ax.imshow(brightness(data[simulation]), extent=extent, aspect="auto", cmap=SIDE_CMAPS.get(simulation, "gray"), vmin=low, vmax=high, alpha=alpha)
    return [artist]


def draw_scale_bars(ax, x_width, y_width, width, font_size):
    """Add distance and delay scale bars and return their artists for later removal."""
    x_len, y_len = nice_length(x_width * 0.18), nice_length(y_width * 0.18)
    bar_w, bar_h = x_len / x_width, y_len / y_width
    kw = dict(transform=ax.transAxes, color="white")
    return [
        *ax.plot([BAR_X - bar_w, BAR_X], [DIST_Y, DIST_Y], lw=width, **kw),
        *ax.plot([BAR_X, BAR_X], [TWT_Y, TWT_Y + bar_h], lw=width, **kw),
        ax.text(BAR_X - bar_w / 2, DIST_Y + 0.018, f"{x_len:g} km", ha="center", va="bottom", fontsize=font_size, bbox=BOX, **kw),
        ax.text(BAR_X - 0.015, TWT_Y + bar_h / 2, f"{y_len:g} μs", ha="right", va="center", fontsize=font_size, bbox=BOX, **kw),
    ]


def linked(label, value, low, high, step):
    """Create a slider and text box that stay synchronized on both the Python and browser sides."""
    slider = widgets.FloatSlider(value=value, min=low, max=high, step=step, description=label, readout=False, layout=widgets.Layout(width="260px"))
    box = widgets.FloatText(value=value, step=step, layout=widgets.Layout(width="60px"))
    widgets.link((slider, "value"), (box, "value"))
    return slider, box


def title(text):
    return widgets.HTML(f"<div style='text-align:center'><b>{text}</b></div>")


def row(slider, box):
    return widgets.HBox([slider, box])


def display_viewer(profile):
    """Build and display the interactive radargram viewer, updating artists in place."""
    distance, delay, latitude = profile["distance"], profile["delay"], profile["latitude"]
    fig, (ax, ax_map, ax_geom) = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [4, 1, 1]})
    ax_phase = ax_geom.twinx()
    ax_phase.yaxis.tick_right()
    ax_lat = ax.twiny()
    ax_lat.patch.set_visible(False)
    ax_lat.xaxis.tick_top()
    ax_lat.xaxis.set_label_position("top")
    ax_lat.set_xlabel("Latitude (°)")

    # Persistent artists are created once and updated in place
    radar = ax.imshow(profile["power_db"], extent=[0, distance[-1], delay[-1], 0], aspect="auto", cmap="gray")
    obs_text = ax.text(0.985, 0.98, profile["obs"], transform=ax.transAxes, color="white", ha="right", va="top", bbox=BOX)
    emap_artist = ax_map.imshow(profile["browse"]["emap"], extent=[0, distance[-1], 0, 1], aspect="auto")
    ax_map.set(yticks=[], ylim=(0, 1), ylabel="Echo power")
    ax_geom.plot(distance, profile["sza"], color="darkorange", lw=1)
    ax_phase.plot(distance, profile["phase"], color="purple", lw=1)
    ax_geom.set(ylabel="SZA (°)")
    ax_geom.yaxis.label.set_color("darkorange")
    ax_geom.tick_params(axis="y", labelcolor="darkorange")
    ax_phase.set_ylabel("Phase distortion", color="purple")
    ax_phase.yaxis.set_label_position("right")
    ax_phase.tick_params(axis="y", labelcolor="purple")

    overlay_artists, bar_artists = [], []
    last_dataset = {"value": "PDS"}

    def update_latitude_ticks(_=None):
        left, right = ax.get_xlim()
        ticks = ax.get_xticks()
        ticks = ticks[(ticks >= min(left, right)) & (ticks <= max(left, right))]
        ax_lat.set_xlim(ax.get_xlim())
        ax_lat.set_xticks(ticks)
        ax_lat.set_xticklabels([f"{lat:.2f}" for lat in np.interp(ticks, distance, latitude)])

    ax.callbacks.connect("xlim_changed", update_latitude_ticks)

    # Controls
    zoom = widgets.SelectionSlider(options=list(range(1, 31)), value=1, description="Zoom")
    radar_min, radar_min_box = linked("Min (dB)", -50, -70, -30, 1)
    radar_max, radar_max_box = linked("Max (dB)", -10, -30, 10, 1)
    clutter_min, clutter_min_box = linked("Min", 0, 0, 1, 0.01)
    clutter_max, clutter_max_box = linked("Max", 0.9, 0, 1, 0.01)
    sim_shift, sim_shift_box = linked("Shift", 0, -50, 50, 1)
    fig_width, fig_width_box = linked("Width (in)", 12, 4, 20, 0.5)
    fig_height, fig_height_box = linked("Height (in)", 6, 2, 10, 0.5)
    scale_width, scale_width_box = linked("Scale width", 5, 1, 10, 1)
    scale_font, scale_font_box = linked("Scale font", 18, 8, 30, 1)
    radar_font, radar_font_box = linked("Label font", 18, 8, 30, 1)
    dataset = widgets.Dropdown(options=["PDS"] + sorted(profile["extra"]), value="PDS", description="Dataset")
    clutter_type = widgets.Dropdown(description="Display")
    show_clutter = widgets.Checkbox(value=True, description="Show simulation")
    clutter_alpha = widgets.FloatSlider(value=0.5, min=0.1, max=1, step=0.05, description="Opacity")
    show_map = widgets.Checkbox(value=True, description="Show echo map")
    show_geom = widgets.Checkbox(value=True, description="Show SZA / phase")

    def update_clutter_options(_=None):
        data = dataset_data(profile, dataset.value)
        options = [name for name in ("combined", "right", "left") if name in data]
        if "right" in data and "left" in data:
            options.append("right + left")
        clutter_type.options = options
        if clutter_type.value not in options:
            clutter_type.value = options[0] if options else None

    def render(_=None):
        """Update the radargram, overlay, scale bars, and side panels without recreating the figure."""
        x_width, y_width = distance[-1] / zoom.value, delay[-1] / zoom.value
        cx = distance[-1] / 2 if zoom.value == 1 else float(np.clip(np.mean(ax.get_xlim()), x_width / 2, distance[-1] - x_width / 2))
        cy = delay[-1] / 2 if zoom.value == 1 else float(np.clip(np.mean(ax.get_ylim()), y_width / 2, delay[-1] - y_width / 2))
        xlim = (0.0, float(distance[-1])) if zoom.value == 1 else (cx - x_width / 2, cx + x_width / 2)

        radar.set_clim(radar_min.value, radar_max.value)
        obs_text.set_fontsize(radar_font.value)
        for artist in overlay_artists + bar_artists:
            artist.remove()
        overlay_artists[:] = []
        if show_clutter.value and clutter_type.value:
            overlay_artists[:] = draw_overlay(ax, profile, dataset.value, clutter_type.value, clutter_alpha.value, clutter_min.value, clutter_max.value, sim_shift.value)
        bar_artists[:] = draw_scale_bars(ax, x_width, y_width, scale_width.value, scale_font.value)

        # Update persistent echo map artist only when the dataset changes
        if dataset.value != last_dataset["value"]:
            data = dataset_data(profile, dataset.value)
            emap_artist.set_data(data.get("emap", profile["browse"]["emap"]))
            last_dataset["value"] = dataset.value

        # Show only the enabled panels, then stack them from the bottom up
        ax_map.set_visible(show_map.value)
        ax_geom.set_visible(show_geom.value)
        ax_phase.set_visible(show_geom.value)
        panels = ([ax_geom] if show_geom.value else []) + ([ax_map] if show_map.value else []) + [ax]
        for panel in (ax, ax_map, ax_geom):
            panel.set_xlabel("")
            panel.tick_params(axis="x", labelbottom=panel is panels[0])
        panels[0].set_xlabel("Along-track distance (km)")

        bottom, top, gap = 0.08, 0.92, 0.02
        heights = np.array([4 if panel is ax else 1 for panel in panels], dtype=float)
        heights *= (top - bottom - gap * (len(panels) - 1)) / heights.sum()
        y = bottom
        for panel, height in zip(panels, heights):
            panel.set_position([0.05, y, 0.90, height])
            y += height + gap
        if show_geom.value:
            ax_phase.set_position(ax_geom.get_position())
        ax_lat.set_position(ax.get_position())

        # Set the shared x-limits last, since the panels share the radargram's x-axis
        ax.set(xlim=xlim, ylim=(cy + y_width / 2, cy - y_width / 2), ylabel="TWT (μs)")
        fig.set_size_inches(fig_width.value, fig_height.value)
        fig.canvas.draw_idle()

    dataset.observe(update_clutter_options, names="value")
    watched = [zoom, radar_min, radar_max, clutter_min, clutter_max, sim_shift, fig_width, fig_height, scale_width, scale_font, radar_font, show_map,
               show_geom, show_clutter, clutter_alpha, clutter_type, dataset]
    for widget in watched:
        widget.observe(render, names="value")
    update_clutter_options()
    render()

    # Figure export
    save_all = widgets.Button(description="Save whole figure")
    save_radar = widgets.Button(description="Save radargram panel")

    def save_all_fig(_):
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / f"fig_{profile['obs']}.png", dpi=300, bbox_inches="tight")

    def save_radar_fig(_):
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        fig.savefig(FIGURES_DIR / f"rad_{profile['obs']}.png", dpi=300, pad_inches=0, bbox_inches=ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted()))

    save_all.on_click(save_all_fig)
    save_radar.on_click(save_radar_fig)

    # Profile information
    info = profile["info"]
    info_html = widgets.HTML(
        value="<div style='text-align:center'><b>Radargram information</b></div>"
        f"Observation date: {escape(info['date'])}<br>"
        f"Subsolar longitude (Ls): {escape(info['ls'])}<br>"
        f"Chirp type: {escape(info['chirp'])}<br>"
        f"Aperture duration: {escape(info['aperture'])} s<br>"
        f"Doppler bandwidth: {escape(info['doppler'])} Hz<br>"
        f"Number of looks: {escape(info['looks'])}<br>"
        f"Window type: {escape(info['window'])}"
    )

    radar_box = widgets.VBox([title("Radargram"), zoom, row(radar_min, radar_min_box), row(radar_max, radar_max_box)])
    clutter_box = widgets.VBox([title("Clutter simulation"), dataset, show_clutter, clutter_type, clutter_alpha, row(clutter_min, clutter_min_box),
                                row(clutter_max, clutter_max_box), row(sim_shift, sim_shift_box)])
    figure_box = widgets.VBox([title("Figure"), row(fig_width, fig_width_box), row(fig_height, fig_height_box), row(scale_width, scale_width_box),
                               row(scale_font, scale_font_box), row(radar_font, radar_font_box), show_map, show_geom, save_all, save_radar])
    spacer = widgets.Box(layout=widgets.Layout(width="16px", flex="0 0 16px"))
    display(widgets.HBox([radar_box, clutter_box, figure_box, spacer, info_html], layout=widgets.Layout(align_items="flex-start")))
