import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import linregress
from matplotlib.colors import Normalize

# ----------------------------
# LOAD LAKE DATA
# ----------------------------

df = pd.read_csv(
    "SEAK_WaterIsotopeDataset_20260929.csv",
    low_memory=False
)

# numeric fields
for col in ["d18O", "d2H", "Lake_area (km2)", "Latitude", "Depth_meters"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# calculate d-excess
df["dxs"] = df["d2H"] - 8 * df["d18O"]

# ----------------------------
# LOAD MONTHLY PRECIP DATA
# ----------------------------

ppt = pd.read_csv(
    "Sitka_monthly_amount_weighted_isotopes_with_uncertainty.csv"
)

month_labels = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec"
}

ppt["month_abbrev"] = (
    ppt["month"]
    .astype(int)
    .map(month_labels)
)

# maximum precipitation d18O (+SE)
d18O_max_line = (
    ppt["d18O_w"] + ppt["d18O_wSE"]
).max()

# minimum precipitation d-excess (-SE)
dxs_min_line = (
    ppt["dxs_w"] - ppt["dxs_wSE"]
).min()

# ----------------------------
# FILTER DATA
# ----------------------------

lake = df[
    df["d18O"].notna()
    & df["d2H"].notna()
    & df["Lake_area (km2)"].notna()
    & df["Depth_meters"].notna()
].copy()

# exclude Essowah
lake = lake[
    ~lake["collectionLocation_MultipleYears"]
    .str.contains("Essowah", case=False, na=False)
].copy()

# split by depth

surface = lake[
    lake["Depth_meters"] <= 1
].copy()

subsurface = lake[
    lake["Depth_meters"] > 1
].copy()


lat_norm = Normalize(
    vmin=surface["Latitude"].min(),
    vmax=surface["Latitude"].max()
)

# ----------------------------
# CREATE LAKE GROUPING VARIABLE
# ----------------------------

surface["Lake_ID"] = (
    surface["collectionLocation_MultipleYears"]
    .replace("", np.nan)
    .fillna(surface["Site_Name"])
)

# ----------------------------
# ONE VALUE PER LAKE
# ----------------------------

surface_means = (
    surface.groupby("Lake_ID", dropna=False)
    .agg(
        {
            "d18O": ["mean", "count"],
            "dxs": "mean",
            "Lake_area (km2)": "first",
            "Latitude": "first",
        }
    )
)

surface_means.columns = [
    "d18O",
    "n_surface",
    "dxs",
    "Lake_area (km2)",
    "Latitude"
]

surface_means = surface_means.reset_index()

print(f"{len(surface_means)} lakes included in regression")

# means from lakes sampled >1 time
multi_sample_means = surface_means[
    surface_means["n_surface"] > 1
].copy()

single_sample_means = surface_means[
    surface_means["n_surface"] == 1
].copy()

multi_sample_means = surface_means[
    surface_means["n_surface"] > 1
].copy()

# ----------------------------
# REGRESSIONS
# ----------------------------

surface_means["log_area"] = np.log10(
    surface_means["Lake_area (km2)"]
)

reg18 = linregress(
    surface_means["log_area"],
    surface_means["d18O"]
)

regdx = linregress(
    surface_means["log_area"],
    surface_means["dxs"]
)

xfit = np.linspace(
    surface_means["log_area"].min(),
    surface_means["log_area"].max(),
    200
)

y18 = reg18.slope * xfit + reg18.intercept
ydx = regdx.slope * xfit + regdx.intercept

p18_text = (
    "p < 0.001"
    if reg18.pvalue < 0.001
    else f"p = {reg18.pvalue:.3f}"
)

pdx_text = (
    "p < 0.001"
    if regdx.pvalue < 0.001
    else f"p = {regdx.pvalue:.3f}"
)

# ----------------------------
# PLOT
# ----------------------------

fig, axs = plt.subplots(
    2,
    1,
    figsize=(9, 11),
    sharex=True
)

cmap = "viridis"

xmin = surface["Lake_area (km2)"].min()

# extend plotting range farther left
xleft = xmin * 0.3

# precipitation reference location
ppt_x = xmin * 0.4

# ----------------------------
# δ18O PANEL
# ----------------------------

sc = axs[0].scatter(
    surface["Lake_area (km2)"],
    surface["d18O"],
    c=surface["Latitude"],
    cmap=cmap,
    norm=lat_norm,
    marker="o",
    s=30,
    edgecolor="k",
    linewidth=0.35,
    alpha=0.85,
    zorder=2
)

axs[0].scatter(
    subsurface["Lake_area (km2)"],
    subsurface["d18O"],
    c=subsurface["Latitude"],
    cmap=cmap,
    norm=lat_norm,
    marker="s",
    s=30,
    edgecolor="k",
    linewidth=0.35,
    alpha=0.85,
    zorder=2
)

axs[0].scatter(
    single_sample_means["Lake_area (km2)"],
    single_sample_means["d18O"],
    c=single_sample_means["Latitude"],
    cmap=cmap,
    norm=lat_norm,
    s=70,              # slightly larger than the 50-pt surface symbols
    edgecolor="k",
    linewidth=0.8,
    zorder=4
)

# only repeated-sample lakes get the bold symbol
axs[0].scatter(
    multi_sample_means["Lake_area (km2)"],
    multi_sample_means["d18O"],
    c=multi_sample_means["Latitude"],
    cmap=cmap,
    norm=lat_norm,
    s=90,
    edgecolor="black",
    linewidth=1.5,
    zorder=5
)

# precipitation monthly means
axs[0].scatter(
    np.repeat(ppt_x, len(ppt)),
    ppt["d18O_w"],
    marker="s",
    s=35,
    facecolor="white",
    edgecolor="black",
    linewidth=0.75,
    zorder=7
)

axs[0].axhline(
    d18O_max_line,
    color="0.4",
    linestyle="--",
    linewidth=1,
    zorder=1
)

for _, r in ppt.iterrows():

    month = r["month_abbrev"]

    label = month

    if month == "Feb":
        label = "Feb, Nov"

    elif month == "Nov":
        continue

    elif month == "Sep":
        label = "Sep, Jun"

    elif month == "Jun":
        continue

    if month == "Feb":
        y = r["d18O_w"] + 0.1

    elif month == "Sep":
        y = r["d18O_w"] - 0.1

    else:
        y = r["d18O_w"]

    axs[0].text(
        ppt_x * 1.2,
        y,
        label,
        fontsize=7,
        va="center"
    )

axs[0].plot(
    10 ** xfit,
    y18,
    "k--",
    lw=2,
    zorder=4
)

axs[0].text(
    0.30,
    0.90,
    (
        rf"$\delta^{{18}}O$ = "
        f"{reg18.slope:.2f} log$_{{10}}$(area) "
        f"+ {reg18.intercept:.2f}\n"
        rf"$R^2$ = {reg18.rvalue**2:.2f}, "
        f"{p18_text}, "
        f"n = {len(surface_means)} lakes"
    ),
    transform=axs[0].transAxes,
    fontsize=11
)

axs[0].set_ylabel(
    r"$\delta^{18}O$ (‰ VSMOW)",
    fontsize=13
)

# ----------------------------
# D-EXCESS PANEL
# ----------------------------

axs[1].scatter(
    surface["Lake_area (km2)"],
    surface["dxs"],
    c=surface["Latitude"],
    cmap=cmap,
    norm=lat_norm,
    marker="o",
    s=30,
    edgecolor="k",
    linewidth=0.35,
    alpha=0.85,
    zorder=2
)

axs[1].scatter(
    subsurface["Lake_area (km2)"],
    subsurface["dxs"],
    c=subsurface["Latitude"],
    cmap=cmap,
    norm=lat_norm,
    marker="s",
    s=30,
    edgecolor="k",
    linewidth=0.35,
    alpha=0.85,
    zorder=2
)

axs[1].scatter(
    single_sample_means["Lake_area (km2)"],
    single_sample_means["dxs"],
    c=single_sample_means["Latitude"],
    cmap=cmap,
    norm=lat_norm,
    s=70,
    edgecolor="k",
    linewidth=0.8,
    zorder=4
)

axs[1].scatter(
    multi_sample_means["Lake_area (km2)"],
    multi_sample_means["dxs"],
    c=multi_sample_means["Latitude"],
    cmap=cmap,
    norm=lat_norm,
    s=90,
    edgecolor="black",
    linewidth=1.5,
    zorder=5
)

# precipitation monthly means
axs[1].scatter(
    np.repeat(ppt_x, len(ppt)),
    ppt["dxs_w"],
    marker="s",
    s=35,
    facecolor="white",
    edgecolor="black",
    linewidth=0.75,
    zorder=7
)

for _, r in ppt.iterrows():

    month = r["month_abbrev"]

    label = month

    if month == "Jan":
        label = "Jan, Jun"

    elif month == "Jun":
        continue

    if month == "Oct":
        yd = r["dxs_w"] + 0.4
    
    elif month == "Jan":
        yd = r["dxs_w"] + 0.3

    elif month == "Dec":
        yd = r["dxs_w"] - 0.2

    elif month == "Apr":
        yd = r["dxs_w"] - 0.2
    
    # elif month == "Sep":
    #     yd = r["dxs_w"] - 0.1

    elif month == "May":
        yd = r["dxs_w"] - 0.3

    else:
        yd = r["dxs_w"]

    axs[1].text(
        ppt_x * 1.2,
        yd-0.05,
        label,
        fontsize=7,
        va="center"
    )

axs[1].axhline(
    dxs_min_line,
    color="0.4",
    linestyle="--",
    linewidth=1,
    zorder=1
)

axs[1].plot(
    10 ** xfit,
    ydx,
    "k--",
    lw=2,
    zorder=4
)

axs[1].text(
    0.30,
    0.90,
    (
        rf"$d_{{xs}}$ = "
        f"{regdx.slope:.2f} log$_{{10}}$(area) "
        f"+ {regdx.intercept:.2f}\n"
        rf"$R^2$ = {regdx.rvalue**2:.2f}, "
        f"{pdx_text}, "
        f"n = {len(surface_means)} lakes"
    ),
    transform=axs[1].transAxes,
    fontsize=11
)

axs[1].set_ylabel(
    "Deuterium excess (‰)",
    fontsize=13
)

axs[1].set_xlabel(
    "Lake area (km²)",
    fontsize=13
)

# ----------------------------
# FORMATTING
# ----------------------------

for ax in axs:
    ax.set_xscale("log")
    ax.set_xlim(left=xleft)

fig.subplots_adjust(
    hspace=0.05,
    right=0.84
)

cbar = fig.colorbar(
    sc,
    ax=axs,
    shrink=0.42,
    fraction=0.035,
    pad=0.03
)

cbar.set_label(
    "Lake latitude (°N)",
    fontsize=12
)

# ----------------------------
# LEGEND
# ----------------------------

legend_elements = [
    Line2D(
        [0], [0],
        marker='o',
        color='none',
        markerfacecolor='lightgray',
        markeredgecolor='k',
        markersize=8,
        label='Surface (0–1 m depth)'
    ),
    Line2D(
        [0], [0],
        marker='s',
        color='none',
        markerfacecolor='lightgray',
        markeredgecolor='k',
        markersize=8,
        label='Subsurface (>1 m depth)'
    ),
    Line2D(
        [0], [0],
        marker='o',
        color='none',
        markerfacecolor='lightgray',
        markeredgecolor='k',
        markeredgewidth=2,
        markersize=12,
        label='Mean of repeated surface samples'
    ),
    Line2D(
        [0], [0],
        marker='s',
        color='none',
        markerfacecolor='white',
        markeredgecolor='k',
        markersize=7,
        label='Sitka precipitation monthly mean'
    ),

    Line2D(
        [0], [0],
        linestyle='--',
        color='0.5',
        linewidth=1,
        label='Monthly precipitation range limit'
    ),
    
    # Line2D(
    #     [0], [0],
    #     linestyle='--',
    #     color='k',
    #     label='Regression'
    # )
]

axs[1].legend(
    handles=legend_elements,
    loc='lower right',
    frameon=True
)

# ----------------------------
# SAVE / SHOW
# ----------------------------

fig.savefig(
    "lakeArea_Isotope.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    "lakeArea_Isotope.pdf",bbox_inches='tight',pad_inches=.05)

# plt.tight_layout()
# plt.show()