#!/usr/bin/env python3

"""
Script: one-dimensional projections of delta-chi-square maps in DUNE style.

Reads the same rows as `script_compare_contour.py` (1D axes in the -x and -y columns,
a delta-chi-square map in the -z column) and draws delta-chi-square against the
y column, the parameter that is kept. The x column is profiled (minimum along x at
every y); with `--fixed_x` a dashed curve shows the same map at that x value instead,
and with `--fixed_only` that curve is the only one, drawn solid (the thesis figures:
the effect of a free x is shown by the contours of `script_compare_contour.py`).

With one parameter left, n sigma is delta-chi-square = n^2 (`--sigmas`, horizontal
lines), and sqrt(delta-chi-square) at a value of y is the significance that excludes it.

Curves (`--curves`):
  * Config: one curve per --configs entry; `--combined` adds the sum of all maps;
  * Study / _Datafile: one curve per study, each summed over --configs.
Maps are summed before they are projected, so all samples share the same x value.
`--project` adds the given configs again, scaled to `--project_scale` times the
exposure of `--project_datafile` (delta-chi-square proportional to exposure).

The 1, 2, ... sigma intervals and the significance at every --vertical value are printed.
"""

from _bootstrap import ensure_src_path

ensure_src_path()

import copy
import json

from matplotlib.lines import Line2D
from rich import print as rprint

from lib import *
from lib.exports import save_figure_to_paths
from lib.imports import import_data
from lib.plot import add_centered_suptitle, apply_legend_style, create_common_subplots, draw_vertical_lines
from lib.profile import interval, project_map, significance_at
from lib.selection import filter_dataframe
from common_args import add_common_args

parser = argparse.ArgumentParser(description="Project delta-chi-square maps onto one parameter")
add_common_args(
    parser,
    [
        "datafile", "configs", "names", "variables", "x", "y", "z", "iterable", "select", "save_values",
        "remove_value", "labelx", "labely", "rangex", "rangey", "vertical", "vertical_label", "title",
        "output", "subfolder", "debug",
    ],
    overrides={
        "datafile": {"required": True},
        "x": {"required": True, "help": "Column with the axis of the parameter that is projected out"},
        "y": {"required": True, "help": "Column with the axis of the parameter that is kept (drawn on the x axis)"},
        "z": {"required": True, "help": "Column with the delta-chi-square map, shape (len(y), len(x))"},
    },
)
parser.add_argument("--curves", default="Config", choices=["Config", "Study", "_Datafile"], help="Column that splits the curves")
parser.add_argument("--curve_labels", type=str, default=None, help="JSON mapping of curve values to legend labels, also sets their order")
parser.add_argument("--reference_curve", type=str, default=None, help="With --curves Study: the study drawn in black (default: the first)")
parser.add_argument("--combined", action="store_true", help="With --curves Config: add the sum of all configurations")
parser.add_argument("--combined_only", action="store_true", help="Draw only the sum of all configurations")
parser.add_argument("--combined_label", type=str, default="Combined", help="Legend label of the sum")
parser.add_argument("--fixed_x", type=float, default=None, help="Also draw the map at this x value, dashed")
parser.add_argument("--fixed_curves", default="combined", choices=["combined", "all"], help="Curves that get the --fixed_x line")
parser.add_argument("--fixed_only", action="store_true", help="Draw only the --fixed_x curves, solid, for every map")
parser.add_argument("--profiled_label", type=str, default="Profiled", help="Legend label of the solid lines")
parser.add_argument("--fixed_label", type=str, default="Fixed", help="Legend label of the dashed lines")
parser.add_argument("--project", nargs="+", type=str, default=None, help="Configs added once more, scaled in exposure")
parser.add_argument("--project_datafile", type=str, default=None, help="Datafile of the --project maps")
parser.add_argument("--project_scale", type=float, default=1.0, help="Exposure scale factor of the --project maps")
parser.add_argument("--sigmas", nargs="+", type=float, default=[1, 2, 3, 4], help="Significance levels drawn as horizontal lines")
parser.add_argument("--unit", type=float, default=1.0, help="Unit of the kept parameter, e.g. 1e-5")
parser.add_argument("--vertical_label_height", type=float, default=0.6, help="Height of the --vertical labels (axes fraction)")
parser.add_argument("--filename", type=str, required=True, help="Name of the output file, without extension")


def sum_maps(rows):
    """Sum the maps of `rows`, which must share their axes."""
    x = y = total = None
    for _, row in rows.iterrows():
        xi, yi, zi = (np.asarray(row[c], dtype=float) for c in (args.x, args.y, args.z))
        if total is None:
            x, y, total = xi, yi, zi.copy()
        elif xi.shape == x.shape and yi.shape == y.shape and np.allclose(xi, x) and np.allclose(yi, y):
            total = total + zi
        else:
            raise ValueError("The maps to be summed do not share their axes.")
    return x, y, total


def select_configs(df, configs):
    rows = df[df["Config"].isin(configs)] if configs is not None else df
    missing = set(configs or []) - set(rows["Config"])
    if missing:
        raise ValueError(f"No map for {sorted(missing)}: the sum would be incomplete.")
    return rows


def projected_map():
    proj_args = copy.copy(args)
    proj_args.configs = list(args.project)
    proj_args.datafile = [args.project_datafile]
    rows = select_configs(filter_dataframe(import_data(proj_args), proj_args), args.project)
    x, y, z = sum_maps(rows)
    return x, y, args.project_scale * z


def build_curves(df):
    """List of (label, color, x, y, z, is_combined)."""
    labels = json.loads(args.curve_labels) if args.curve_labels else {}
    curves = []
    if args.curves == "Config":
        rows = select_configs(df, args.configs)
        x, y, total = sum_maps(rows)
        if not args.combined_only:
            for config in args.configs:
                xi, yi, zi = sum_maps(rows[rows["Config"] == config])
                label = labels.get(config, f"{config.split('_')[0].upper()} {config_dict.get(config, config)}")
                curves.append((label, config_color.get(config, "C0"), xi, yi, zi, False))
        if args.project:
            total = total + projected_map()[2]
        if args.combined or args.combined_only:
            curves.append((args.combined_label, "black", x, y, total, True))
        return curves

    values = list(labels) or list(df[args.curves].astype(str).unique())
    reference = args.reference_curve or values[0]
    colors = {v: f"C{i + 1}" for i, v in enumerate(v for v in values if v != reference)}
    for value in values:
        rows = df[df[args.curves].astype(str) == value]
        x, y, total = sum_maps(select_configs(rows, args.configs))
        curves.append((labels.get(value, value), colors.get(value, "black"), x, y, total, value == reference))
    return curves


def main():
    df = import_data(args)
    if df.empty:
        rprint("[yellow]Warning:[/yellow] No datafiles found. Exiting...")
        return
    df = filter_dataframe(df, args)

    fig, ax = create_common_subplots()
    unit = args.unit
    rangex = args.rangex
    any_fixed = False
    handles = []
    # The curves stop just above the highest level; the space over it holds the legend.
    y_top = 1.08 * max(args.sigmas) ** 2

    for label, color, x, y, z, is_main in build_curves(df):
        projections = [("-", args.fixed_x)] if args.fixed_only else [("-", None)]
        if not args.fixed_only and args.fixed_x is not None and (is_main or args.fixed_curves == "all"):
            projections.append(("--", args.fixed_x))
            any_fixed = True
        for linestyle, fixed_x in projections:
            y_fine, delta_chi2, _ = project_map(x, y, z, fixed_x=fixed_x)
            visible = np.where(delta_chi2 <= y_top, delta_chi2, np.nan)
            ax.plot(y_fine / unit, visible, color=color, linestyle=linestyle, linewidth=2.5 if is_main else 2, zorder=4 if is_main else 3)
            kind = "profiled" if fixed_x is None else f"{args.x}={fixed_x:g}"
            edges = ", ".join(
                "{:g} sigma [{:.3f}, {:.3f}]".format(n, *(e / unit for e in interval(y_fine, delta_chi2, n))) for n in args.sigmas
            )
            points = ", ".join(
                f"{v:g}: {significance_at(y_fine, delta_chi2, v * unit):.2f} sigma" for v in (args.vertical or [])
            )
            print(f"{label} ({kind}): {edges} | {points}", flush=True)
        handles.append(Line2D([0], [0], color=color, linewidth=2.5, label=label))

    if args.fixed_only:
        handles.append(Line2D([0], [0], linestyle="none", label=args.fixed_label))
    if any_fixed:
        handles.append(Line2D([0], [0], color="gray", linewidth=2, linestyle="-", label=args.profiled_label))
        handles.append(Line2D([0], [0], color="gray", linewidth=2, linestyle="--", label=args.fixed_label))

    if rangex is not None:
        ax.set_xlim(*rangex)
    ax.set_ylim(*(args.rangey if args.rangey is not None else (0, 1.6 * max(args.sigmas) ** 2)))

    for sigma in args.sigmas:
        ax.axhline(sigma**2, color="gray", linestyle=":", linewidth=1, zorder=1)
        ax.annotate(
            f"{sigma:g}$\\sigma$", xy=(1, sigma**2), xycoords=ax.get_yaxis_transform(), xytext=(4, 0),
            textcoords="offset points", ha="left", va="center", color="gray", fontsize=legendfontsize,
        )
    draw_vertical_lines(ax, args.vertical, labels=args.vertical_label, label_y=args.vertical_label_height)

    ax.set_xlabel(args.labelx or args.y)
    ax.set_ylabel(args.labely or r"$\Delta\chi^{2}$")
    apply_legend_style(ax, handles=handles, labels=[h.get_label() for h in handles], loc="upper center", ncol=2, fontsize="large")
    if args.title:
        add_centered_suptitle(fig, args.title, fontsize=titlefontsize)
    save_figure_to_paths(fig, args.output, f"{args.filename}.png", "output/plots", rprint_func=rprint, subfolder=args.subfolder)


if __name__ == "__main__":
    args = parser.parse_args()
    if args.fixed_only and args.fixed_x is None:
        parser.error("--fixed_only needs --fixed_x")
    main()
