#!/usr/bin/env python3
"""
create_movies_talks.py — clean rest-mass density movies for talk slides.

Renders the equatorial (x-y) slice of one quantity of one run (--var: log10
rest-mass density [g/cm^3] by default, or Y_e or temperature; several give one
movie each) as a square movie for slides (beamer + pdfpc): jet colormap (Y_e:
plasma below 0.5, greens above, as in the other Y_e plots) with a fixed range
over the whole movie, a square domain centred on the origin (+-200
km), slide-sized axes, ticks, labels, colorbar and time stamp, no title and no
mesh-refinement outlines.  The colormap's lowest colour is the slide background
(--cmap-bottom, default #00172E of the talk theme): the colormap blends
linearly from it into the colormap over the lowest --cmap-blend of the range
and is the colormap itself above.  The same colour fills the figure background and every pixel outside
the data (or below the range), so the movie blends into the slide.  --xz adds
an x-z panel next to the x-y one (wider frame).

Outputs, in --outdir (default <simpath>/Figs/talk_movies/):
    <name>.mp4                      H.264, yuv420p, even size, --fps (square)
    <name>_poster.png               one still at --poster-time, same settings
    <name>_settings.txt             one line: colormap, bottom colour, blend,
                                    range, domain, times
The frames are rendered (--size px high) into a temporary folder, removed once
the movie is encoded (kept if encoding fails).
with <name> = <var>_xy or <var>_xy_xz.  Times are given in M (code units) and
shown in ms, after merger if the merger time is known (--t-merger, else
<simpath>/analysis/merger_time.txt from run_analysis.sh).

    python3 create_movies_talks.py --simpath /path/to/run [--var dens ye] [--xz] \\
        [--range 1e5 1e15] [--cmap-bottom '#00172E'] [--cmap-blend 0.12] \\
        [--half-width 200] [--t-start 2500] [--t-end 7000] [--poster-time 3300]

The data are read exactly as for the other movies (BNS_all.py segments and
frame times, BNS_compare.py nearest-cell sampling of the AMR blocks); those
movies are not touched.
"""

import argparse
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, Normalize, to_hex, to_rgb

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import BNS_all as bns                                   # noqa: E402
from BNS_compare import rasterize                       # noqa: E402
import athenak_units as au                              # noqa: E402

KM_PER_M = bns.spatial_units("cgs")[0]                  # 1 M_sun in km

# Quantities of the bns.prim_xy/xz slices: field, factor to the shown unit,
# log10 or linear, default colormap and range (same fixed ranges as the other
# movies) and colorbar label.
VARS = {
    "dens":        dict(field="dens", scale=au.CODE2CGS_DENS, log=True, cmap="jet",
                        range=(1e5, 1e15), label=r"$\log_{10}\,\rho$ [g cm$^{-3}$]"),
    "ye":          dict(field="s_00", scale=1.0, log=False, cmap=au.YE_CMAP,
                        range=au.YE_RANGE, label=r"$Y_e$"),
    "temperature": dict(field="temperature", scale=1.0, log=False, cmap="jet",
                        range=(0.0, 70.0), label=r"$T$ [MeV]"),
}
SLIDE_BACKGROUND = "#00172E"    # dark slide background of the talk theme
BEFORE_MERGER_MS = 3.0          # default start: this long before merger
POSTER_AFTER_MERGER_MS = 2.0    # default poster frame: this long after merger


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--simpath", required=True,
                   help="Run directory holding the output-XXXX segments.")
    p.add_argument("--outdir", default=None,
                   help="Output directory (default <simpath>/Figs/talk_movies).")
    p.add_argument("--jobname", default="bns", help="AthenaK job name (default bns).")
    p.add_argument("--xz", action="store_true", help="Also show the x-z slice.")
    p.add_argument("--var", nargs="+", choices=list(VARS), default=["dens"],
                   help="Quantities, one movie each (default dens).")
    p.add_argument("--cmap", default=None,
                   help="Matplotlib colormap; default per quantity: " + ", ".join(
                       f"{k} {v['cmap']}" for k, v in VARS.items()) + ".")
    p.add_argument("--cmap-bottom", default=SLIDE_BACKGROUND,
                   help="Lowest colour of the colormap, also figure background and "
                        f"no-data colour: hex code (default {SLIDE_BACKGROUND}) or "
                        "'none' for the plain colormap.")
    p.add_argument("--cmap-blend", type=float, default=0.12,
                   help="Fraction of the range over which the colormap blends from "
                        "--cmap-bottom into --cmap (default 0.12).")
    p.add_argument("--range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                   help="Colour range in the shown unit (rho in g/cm^3, T in MeV); "
                        "default per quantity: " + ", ".join(
                            f"{k} {v['range'][0]:g}-{v['range'][1]:g}" for k, v in VARS.items())
                        + ".  Only with a single --var.")
    p.add_argument("--half-width", type=float, default=200.0,
                   help="Half-width of the square domain [km] (default 200).")
    p.add_argument("--t-merger", type=float, default=None,
                   help="Merger time [M] (default <simpath>/analysis/merger_time.txt).")
    p.add_argument("--t-start", type=float, default=None,
                   help=f"First time [M] (default {BEFORE_MERGER_MS:g} ms before "
                        "merger, or the first output).")
    p.add_argument("--t-end", type=float, default=7000.0,
                   help="Last time [M] (default 7000).")
    p.add_argument("--poster-time", type=float, default=None,
                   help=f"Time [M] of the poster frame (default {POSTER_AFTER_MERGER_MS:g} "
                        "ms after merger, or the last frame).")
    p.add_argument("--every", type=int, default=1, help="Use every Nth output.")
    p.add_argument("--size", type=int, default=1080,
                   help="Frame height in pixels (default 1080; frames are square "
                        "without --xz).")
    p.add_argument("--fps", type=float, default=25.0, help="Movie frame rate.")
    p.add_argument("--crf", type=int, default=18, help="H.264 quality (0-51).")
    p.add_argument("--workers", type=int, default=os.cpu_count(),
                   help="Frames rendered in parallel.")
    return p.parse_args()


def read_merger_time(simpath):
    """t_merger [M] from <simpath>/analysis/merger_time.txt, or None."""
    path = os.path.join(simpath, "analysis", "merger_time.txt")
    try:
        with open(path) as fh:
            for line in fh:
                if line.strip() and not line.lstrip().startswith("#"):
                    return float(line.split()[0])
    except (OSError, ValueError):
        pass
    return None


def talk_cmap(name, bottom=None, blend=0.12, rng=None):
    """Colormap `name` whose lowest colour is exactly `bottom` (hex or None).

    Over the lowest `blend` fraction of the range it blends linearly from
    `bottom` into `name`; above, it is `name` itself (same colours).  The Y_e
    colormap is rebuilt for the range `rng`, so its jump stays at Y_e = 0.5.
    """
    base = au.ye_cmap(*rng) if name == au.YE_CMAP and rng else plt.get_cmap(name)
    if bottom is None:
        return base.copy()
    rgba = base(np.arange(base.N))                 # the colormap's own colours
    x = np.linspace(0.0, 1.0, base.N)
    w = np.clip(x / blend, 0.0, 1.0) if blend > 0 else (x > 0).astype(float)
    rgba[:, :3] = (1 - w)[:, None] * np.array(to_rgb(bottom)) + w[:, None] * rgba[:, :3]
    return ListedColormap(rgba, name=f"{name}_from_{bottom.lstrip('#')}")


def slide_font():
    """Roboto Condensed (the talks' font) if matplotlib has it, else DejaVu Sans."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Roboto Condensed" if "Roboto Condensed" in names else "DejaVu Sans"


def layout(size, xz):
    """Figure size [px] and axes rectangles [figure fractions], fixed per movie."""
    H = size
    # margins for the y label + tick labels (left), x label (bottom), colorbar
    # labels (right) and time stamp (top); one panel then fills a square frame
    side, left, bottom = 0.645 * H, 0.175 * H, 0.15 * H
    panels = [left] + ([left + side + left] if xz else [])
    cbar_x = panels[-1] + side + 0.02 * H
    W = int(round((cbar_x + 0.03 * H + 0.13 * H) / 2)) * 2       # even width
    rects = [[x / W, bottom / H, side / W, side / H] for x in panels]
    cbar = [cbar_x / W, bottom / H, 0.03 * H / W, side / H]
    return W, H, rects, cbar


def render(job):
    """Render one frame (module level, so it can run in worker processes)."""
    s = job["s"]
    hw_m = s["half_width_km"] / KM_PER_M
    cmap = talk_cmap(s["cmap"], s["cmap_bottom"], s["cmap_blend"], s["range"])
    low = cmap(0.0)
    cmap.set_bad(low)
    cmap.set_under(low)
    v = VARS[s["var"]]
    lo, hi = s["range"]
    norm = Normalize(np.log10(lo), np.log10(hi)) if v["log"] else Normalize(lo, hi)
    W, H, rects, cbar_rect = layout(s["size"], s["xz"])
    fs = 26.0 * H / 1080.0
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [s["font"], "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": fs, "text.color": "white",
        "axes.labelcolor": "white", "axes.edgecolor": "white",
        "xtick.color": "white", "ytick.color": "white",
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.top": False, "ytick.right": False,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "xtick.major.size": 0.6 * fs, "ytick.major.size": 0.6 * fs,
    })

    fig = plt.figure(figsize=(W / 100.0, H / 100.0), dpi=100, facecolor=low)
    n = int(round(rects[0][3] * H))                     # panel size in pixels
    panels = [(job["xy"], "y")] + ([(job["xz"], "z")] if s["xz"] else [])
    for rect, (fpath, vert) in zip(rects, panels):
        ax = fig.add_axes(rect, facecolor=low)
        if fpath is not None:
            bd = bns._base_dataset(bns._load_frame(fpath))
            _, _, grid = rasterize(bd, v["field"], (-hw_m, hw_m), (-hw_m, hw_m), n, n)
            img = grid * v["scale"]
            if v["log"]:
                with np.errstate(divide="ignore", invalid="ignore"):
                    img = np.where(img > 0, np.log10(img), -np.inf)
                img[np.isnan(grid)] = np.nan
            im = ax.imshow(img, origin="lower", cmap=cmap, norm=norm,
                           interpolation="nearest",
                           extent=[-s["half_width_km"], s["half_width_km"]] * 2)
        ax.set_xlim(-s["half_width_km"], s["half_width_km"])
        ax.set_ylim(-s["half_width_km"], s["half_width_km"])
        ax.set_aspect("equal")
        ax.locator_params(nbins=5)
        ax.set_xlabel(r"$x$ [km]")
        ax.set_ylabel(rf"${vert}$ [km]")

    cax = fig.add_axes(cbar_rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label(v["label"])
    cb.outline.set_edgecolor("white")

    t = job["t"]
    if s["t_merger"] is not None:
        stamp = rf"$t - t_\mathrm{{merger}} = {(t - s['t_merger']) * au.CODE2MS:5.1f}$ ms"
    else:
        stamp = rf"$t = {t * au.CODE2MS:5.1f}$ ms"
    fig.text(rects[0][0], (rects[0][1] + rects[0][3]) + 0.025, stamp,
             ha="left", va="bottom")

    fig.savefig(job["out"], dpi=100, facecolor=low)
    plt.close(fig)
    return job["out"]


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def main():
    a = parse_args()
    bns.JOBNAME = a.jobname
    output_dirs = bns.find_output_dirs(a.simpath)
    if not output_dirs:
        sys.exit(f"ERROR: no output-XXXX segments under {a.simpath}")

    t_to_xy = bns._collect_frames_by_time(output_dirs, f"{a.jobname}.prim_xy")
    if not t_to_xy:
        sys.exit(f"ERROR: no {a.jobname}.prim_xy outputs under {a.simpath}")
    times_all = sorted(t_to_xy)

    t_merger = a.t_merger if a.t_merger is not None else read_merger_time(a.simpath)
    t_start = a.t_start
    if t_start is None:
        t_start = (t_merger - BEFORE_MERGER_MS / au.CODE2MS if t_merger is not None
                   else times_all[0])
    times = [t for t in times_all if t_start <= t <= a.t_end][::max(1, a.every)]
    if not times:
        sys.exit(f"ERROR: no outputs between t = {t_start:g} and {a.t_end:g} M")

    half_width = a.half_width
    if a.range is not None and len(a.var) > 1:
        sys.exit("ERROR: --range applies to a single --var; run once per quantity")
    bottom = None if a.cmap_bottom.lower() == "none" else a.cmap_bottom
    if bottom is not None:
        try:
            to_rgb(bottom)
        except ValueError:
            sys.exit(f"ERROR: --cmap-bottom {bottom!r} is not a colour (e.g. '#00172E')")
    outdir = a.outdir or os.path.join(a.simpath, "Figs", "talk_movies")
    os.makedirs(outdir, exist_ok=True)
    xz_prefix = f"{a.jobname}.prim_xz" if a.xz else None
    poster_t = a.poster_time
    if poster_t is None:
        poster_t = (t_merger + POSTER_AFTER_MERGER_MS / au.CODE2MS
                    if t_merger is not None else times[-1])
    poster_t = min(times_all, key=lambda t: abs(t - poster_t))
    font = slide_font()

    def ms(t):
        return (t - t_merger) * au.CODE2MS if t_merger is not None else t * au.CODE2MS

    print(f"{len(times)} frames, t = {times[0]:.1f} .. {times[-1]:.1f} M "
          f"({ms(times[0]):.2f} .. {ms(times[-1]):.2f} ms"
          f"{' after merger' if t_merger is not None else ''}), "
          f"domain +-{half_width:g} km, {font}")
    ctx = multiprocessing.get_context(
        "fork" if "fork" in multiprocessing.get_all_start_methods() else None)
    exe = ffmpeg_exe()

    for var in a.var:
        rng = tuple(a.range) if a.range is not None else VARS[var]["range"]
        cmap = a.cmap or VARS[var]["cmap"]
        bg = to_hex(talk_cmap(cmap, bottom, a.cmap_blend, rng)(0.0)).upper()
        name = f"{var}_xy_xz" if a.xz else f"{var}_xy"
        frame_dir = tempfile.mkdtemp(prefix=f".{name}_frames_", dir=outdir)

        settings = dict(var=var, cmap=cmap, cmap_bottom=bottom, cmap_blend=a.cmap_blend,
                        range=rng, half_width_km=half_width,
                        xz=a.xz, size=a.size, t_merger=t_merger, font=font)

        def job(t, out):
            return dict(s=settings, t=t, xy=t_to_xy[t],
                        xz=bns._xz_partner(t_to_xy[t], xz_prefix), out=out)

        jobs = [job(t, os.path.join(frame_dir, f"frame_{i:05d}.png"))
                for i, t in enumerate(times)]
        jobs.append(job(poster_t, os.path.join(outdir, f"{name}_poster.png")))
        print(f"[{name}]")
        with ctx.Pool(max(1, min(a.workers, len(jobs)))) as pool:
            for i, _ in enumerate(pool.imap_unordered(render, jobs), 1):
                if i % 50 == 0 or i == len(jobs):
                    print(f"  rendered {i}/{len(jobs)}", flush=True)

        movie = os.path.join(outdir, f"{name}.mp4")
        if exe is None:
            print(f"WARNING: ffmpeg not found; no movie, frames kept in {frame_dir}")
        else:
            res = subprocess.run([exe, "-y", "-loglevel", "warning",
                                  "-framerate", f"{a.fps:g}",
                                  "-i", os.path.join(frame_dir, "frame_%05d.png"),
                                  "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                                  "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                  "-crf", str(a.crf), "-movflags", "+faststart", movie])
            if res.returncode == 0:
                shutil.rmtree(frame_dir)            # the movie replaces the frames
                print(f"  saved {movie}")
            else:
                print(f"WARNING: ffmpeg failed; frames kept in {frame_dir}")

        fmt = ".0e" if VARS[var]["log"] else "g"
        info = (f"var={var} cmap={cmap} cmap_bottom={bg if bottom else 'none'} "
                f"cmap_blend={a.cmap_blend:g} range={rng[0]:{fmt}}-{rng[1]:{fmt}}"
                f"{' (log10)' if VARS[var]['log'] else ''} "
                f"domain=+-{half_width:g} km {'x-y + x-z' if a.xz else 'x-y'} "
                f"t={times[0]:.1f}-{times[-1]:.1f} M "
                f"({ms(times[0]):.2f}-{ms(times[-1]):.2f} ms"
                f"{' after merger' if t_merger is not None else ''}) "
                f"poster_t={poster_t:.1f} M frames={len(times)} fps={a.fps:g} "
                f"background={bg}")
        with open(os.path.join(outdir, f"{name}_settings.txt"), "w") as fh:
            fh.write(info + "\n")
        print(f"  saved {name}_poster.png and {name}_settings.txt")
        print(f"  background (lowest colour of the colormap): {bg}")


if __name__ == "__main__":
    main()
