import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

# ==================================================
# COLOR PALETTE
# ==================================================

COLORS = {

    # Lakes
    "lake_matched": "#43acf7",
    "lake_unmatched": "#a5d5f8",

    # Rivers / springs
    "river": "#2ca02c",
    "spring": "#A95811",

    # MWLs
    "monthly_mwl": "black",
    "warm_mwl": "#f46d43",
    "cold_mwl": "#2166ac",
}

# ==================================================
# INPUT FILES
# ==================================================

water_file = "SEAK_WaterIsotopeDataset_20260929.csv"
monthly_file = "Sitka_monthly_amount_weighted_isotopes_with_uncertainty.csv"

raw = pd.read_csv(water_file, low_memory=False)

for c in ["d18O", "d2H", "Latitude", "Longitude", "Depth_meters"]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")

# ==================================================
# SUBSETS
# ==================================================

keep = ["Ground", "Lake_or_pond", "River_or_stream", "Spring"]

w = raw[
    raw["Latitude"].between(56, 57.5)
    & raw["Longitude"].between(-136, -134.5)
    & raw["d18O"].notna()
    & raw["d2H"].notna()
    & raw["Type"].isin(keep)
].copy()

# Lakes

lake = w[
    (w["Type"] == "Lake_or_pond")
    & w["Depth_meters"].notna()
].copy()

surface = lake[lake["Depth_meters"].between(0, 1)].copy()
deep = lake[lake["Depth_meters"] > 1].copy()

# ==================================================
# DEFINE LAKE LOCATION ID
# Use collectionLocation_MultipleYears when available,
# otherwise fall back to Site_Name
# ==================================================

lake["Lake_ID"] = lake[
    "collectionLocation_MultipleYears"
].where(
    lake["collectionLocation_MultipleYears"].notna()
    & (
        lake["collectionLocation_MultipleYears"]
        .astype(str)
        .str.strip() != ""
    ),
    lake["Site_Name"]
)

surface = lake[
    lake["Depth_meters"].between(0, 1)
].copy()

deep = lake[
    lake["Depth_meters"] > 1
].copy()

deep_lakes = set(
    deep["Lake_ID"].dropna().unique()
)

surface_matched = surface[
    surface["Lake_ID"].isin(deep_lakes)
].copy()

surface_unmatched = surface[
    ~surface["Lake_ID"].isin(deep_lakes)
].copy()

# Rivers / Springs

rivers = w[w["Type"] == "River_or_stream"]
springs = w[w["Type"] == "Spring"]

# Rivers / Springs
rivers = w[w["Type"] == "River_or_stream"].copy()
springs = w[w["Type"] == "Spring"].copy()

# Samples collected by R. R. Reifenstuhl
rr_name = "R. R. Reifenstuhl"
rr_name2 = "R. R. Reifenstuhl, from a previous publication"

rivers_rr = rivers[rivers["investigator_name"] == rr_name]
rivers_rr2 = rivers[rivers["investigator_name"] == rr_name2]
rivers_other = rivers[rivers["investigator_name"] != rr_name]

springs_rr = springs[springs["investigator_name"] == rr_name]
springs_rr2 = springs[springs["investigator_name"] == rr_name2]
springs_other = springs[springs["investigator_name"] != rr_name]

m = pd.read_csv(monthly_file)

# ==================================================
# REGRESSIONS
# ==================================================

fit_mon = linregress(
    m.d18O_w,
    m.d2H_w
)

fit_surface = linregress(
    surface.d18O,
    surface.d2H
)

fit_match = linregress(
    surface_matched.d18O,
    surface_matched.d2H
)

fit_deep = linregress(
    deep.d18O,
    deep.d2H
)

# fit_river = linregress(
#     rivers.d18O,
#     rivers.d2H
# )

fit_river = linregress(
    rivers_other.d18O,
    rivers_other.d2H
)

# ==================================================
# SENSITIVITY TEST:
# REMOVE LOWEST d18O SAMPLE FROM MATCHED-LAKE SURFACE DATASET
# ==================================================

idx_lowest_match = surface_matched["d18O"].idxmin()

excluded = surface_matched.loc[idx_lowest_match]

surface_matched_no_min = surface_matched.drop(
    index=idx_lowest_match
).copy()

fit_match_no_min = linregress(
    surface_matched_no_min.d18O,
    surface_matched_no_min.d2H
)

print("\nMATCHED-LAKE SURFACE SENSITIVITY TEST")
print("-" * 40)

print(
    f"Original slope = {fit_match.slope:.4f}"
)
print(
    f"Revised slope  = {fit_match_no_min.slope:.4f}"
)

print(
    f"Slope change = "
    f"{100*(fit_match_no_min.slope-fit_match.slope)/fit_match.slope:.1f}%"
)

print()

print(
    f"Original intercept = {fit_match.intercept:.2f}"
)
print(
    f"Revised intercept  = {fit_match_no_min.intercept:.2f}"
)

print()

print(
    f"Original R² = {fit_match.rvalue**2:.3f}"
)
print(
    f"Revised R²  = {fit_match_no_min.rvalue**2:.3f}"
)

print("\nRemoved sample:")

print(
    surface_matched.loc[
        idx_lowest_match,
        [
            "Lake_ID",
            "Site_Name",
            "d18O",
            "d2H",
            "Depth_meters"
        ]
    ]
)

# ==================================================
# FIGURE
# ==================================================

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(13.5, 7.0),
    sharey=True
)

fig.subplots_adjust(wspace=0.03)

ax1.set_box_aspect(1)
ax2.set_box_aspect(1)

xx = np.linspace(
    pd.concat([w.d18O, m.d18O_w]).min() - 0.4,
    pd.concat([w.d18O, m.d18O_w]).max() + 0.4,
    300
)

# ==================================================
# LEFT PANEL (A) - LAKES
# ==================================================

monthly_mwl1, = ax1.plot(
    xx,
    fit_mon.intercept + fit_mon.slope * xx,
    color=COLORS["monthly_mwl"],
    lw=1,
    zorder=1
)

apr_sep_mwl1, = ax1.plot(
    xx,
    -10.34 + 6.58 * xx,
    color=COLORS["warm_mwl"],
    lw=1,
    zorder=1
)

oct_mar_mwl1, = ax1.plot(
    xx,
    7.35 + 7.88 * xx,
    color=COLORS["cold_mwl"],
    lw=1,
    zorder=1
)

surface_all_fit, = ax1.plot(
    xx,
    fit_surface.intercept + fit_surface.slope * xx,
    color=COLORS["lake_unmatched"],
    ls=":",
    lw=2,
    zorder=1
)

# surface_match_fit, = ax1.plot(
#     xx,
#     fit_match.intercept + fit_match.slope * xx,
#     color=COLORS["lake_matched"],
#     ls="-",
#     lw=2,
#     zorder=1
# )

subsurface_fit, = ax1.plot(
    xx,
    fit_deep.intercept + fit_deep.slope * xx,
    color=COLORS["lake_matched"],
    ls="--",
    lw=2,
    zorder=1
)

surface_match_no_min_fit, = ax1.plot(
    xx,
    fit_match_no_min.intercept
    + fit_match_no_min.slope * xx,
    color=COLORS["lake_matched"],
    ls="-",
    lw=2,
    zorder=1
)

ax1.scatter(
    surface_matched.d18O,
    surface_matched.d2H,
    s=55,
    c=COLORS["lake_matched"],
    edgecolors="k",
    zorder=3
)

ax1.scatter(
    surface_unmatched.d18O,
    surface_unmatched.d2H,
    s=35,
    c=COLORS["lake_unmatched"],
    edgecolors="k",
    zorder=3
)

ax1.scatter(
    deep.d18O,
    deep.d2H,
    s=35,
    marker="s",
    c=COLORS["lake_matched"],
    edgecolors="k",
    zorder=3
)

ax1.scatter(
    m.d18O_w,
    m.d2H_w,
    s=70,
    marker="s",
    facecolors="white",
    edgecolors="k",
    zorder=4
)

# Mark excluded sample to look visually the same as the R.R. Reifenstul samples in the R panel

ax1.scatter(
    excluded["d18O"],
    excluded["d2H"],
    s=55,
    c=COLORS["lake_matched"],
    edgecolors="k",
    linewidths=2,
    zorder=4
    # marker="x",
    # s=80,
    # c="black",
    # linewidths=1.5,
    # zorder=6
)

# ax1.scatter(
#     excluded["d18O"],
#     excluded["d2H"],
#     marker="x",
#     s=70,
#     c="black",
#     linewidths=1.2,
#     zorder=6
# )

monthly_mwl1.set_label(
    f"Monthly MWL: y={fit_mon.slope:.2f}x{fit_mon.intercept:+.2f}"
)
apr_sep_mwl1.set_label("Apr-Sep MWL: y=6.58x-10.34")
oct_mar_mwl1.set_label("Oct-Mar MWL: y=7.88x+7.35")

surface_all_fit.set_label(
    f"Surface all: y={fit_surface.slope:.2f}x{fit_surface.intercept:+.2f}"
)

# surface_match_fit.set_label(
#     f"Surface (same as subsurface): y={fit_match.slope:.2f}x{fit_match.intercept:+.2f}"
# )

subsurface_fit.set_label(
    f"Subsurface: y={fit_deep.slope:.2f}x{fit_deep.intercept:+.2f}"
)

surface_match_no_min_fit.set_label(
    f"Surface (same as subsurface): "
    f"y={fit_match_no_min.slope:.2f}x"
    f"{fit_match_no_min.intercept:+.2f}"
)

handles1 = [

    Line2D(
        [0], [0],
        marker="o",
        ls="None",
        mfc=COLORS["lake_matched"],
        mec="k",
        label=f"Surface lake (same as subsurface) (n={len(surface_matched)})"
    ),

    Line2D(
        [0], [0],
        marker="o",
        ls="None",
        mfc=COLORS["lake_unmatched"],
        mec="k",
        label=f"Surface lake (no subsurface) (n={len(surface_unmatched)})"
    ),

    Line2D(
        [0], [0],
        marker="s",
        ls="None",
        mfc=COLORS["lake_matched"],
        mec="k",
        label=f"Lake subsurface (n={len(deep)})"
    ),

    Line2D(
        [0], [0],
        marker="s",
        ls="None",
        mfc="white",
        mec="k",
        label="Monthly precipitation"
    ),

    monthly_mwl1,
    apr_sep_mwl1,
    oct_mar_mwl1,
    surface_all_fit,
    surface_match_no_min_fit,
    #surface_match_fit,
    subsurface_fit,
]

ax1.legend(
    handles=handles1,
    loc="upper left",
    fontsize=8,
    frameon=True
)

# ==================================================
# RIGHT PANEL (B) - RIVERS & SPRINGS
# ==================================================

monthly_mwl2, = ax2.plot(
    xx,
    fit_mon.intercept + fit_mon.slope * xx,
    color=COLORS["monthly_mwl"],
    lw=1,
    zorder=1
)

apr_sep_mwl2, = ax2.plot(
    xx,
    -10.34 + 6.58 * xx,
    color=COLORS["warm_mwl"],
    lw=1,
    zorder=1
)

oct_mar_mwl2, = ax2.plot(
    xx,
    7.35 + 7.88 * xx,
    color=COLORS["cold_mwl"],
    lw=1,
    zorder=1
)

river_fit, = ax2.plot(
    xx,
    fit_river.intercept + fit_river.slope * xx,
    color=COLORS["river"],
    lw=1.5,
    zorder=1
)

# Rivers - all other investigators
ax2.scatter(
    rivers_other.d18O,
    rivers_other.d2H,
    s=52,
    c=COLORS["river"],
    edgecolors="k",
    linewidths=0.8,
    zorder=3
)

# Rivers - R. R. Reifenstuhl
ax2.scatter(
    rivers_rr.d18O,
    rivers_rr.d2H,
    s=52,
    c=COLORS["river"],
    edgecolors="k",
    linewidths=2,
    zorder=4
)

ax2.scatter(
    rivers_rr2.d18O,
    rivers_rr2.d2H,
    s=52,
    c=COLORS["river"],
    edgecolors="dimgray",
    linewidths=2,
    zorder=4
)

# Springs - all other investigators
ax2.scatter(
    springs_other.d18O,
    springs_other.d2H,
    s=48,
    c=COLORS["spring"],
    edgecolors="k",
    linewidths=0.8,
    zorder=3
)

# Springs - R. R. Reifenstuhl
ax2.scatter(
    springs_rr.d18O,
    springs_rr.d2H,
    s=48,
    c=COLORS["spring"],
    edgecolors="k",
    linewidths=2,
    zorder=4
)

ax2.scatter(
    springs_rr2.d18O,
    springs_rr2.d2H,
    s=48,
    c=COLORS["spring"],
    edgecolors="dimgray",
    linewidths=2,
    zorder=4
)

# .scatter(
#     rivers.d18O,
#     rivers.d2H,
#     s=52,
#     c=COLORS["river"],
#     edgecolors="k",
#     zorder=3
# )

# ax2.scatter(
#     springs.d18O,
#     springs.d2H,
#     s=48,
#     c=COLORS["spring"],
#     edgecolors="k",
#     zorder=3
# )

ax2.scatter(
    m.d18O_w,
    m.d2H_w,
    s=70,
    marker="s",
    facecolors="white",
    edgecolors="k",
    zorder=4
)

monthly_mwl2.set_label(
    f"Monthly MWL: y={fit_mon.slope:.2f}x{fit_mon.intercept:+.2f}"
)

apr_sep_mwl2.set_label(
    "Apr-Sep MWL: y=6.58x-10.34"
)

oct_mar_mwl2.set_label(
    "Oct-Mar MWL: y=7.88x+7.35"
)

river_fit.set_label(
    f"River: y={fit_river.slope:.2f}x{fit_river.intercept:+.2f}"
)

handles2 = [

    Line2D(
        [0], [0],
        marker="o",
        ls="None",
        mfc=COLORS["river"],
        mec="k",
        label=f"River (n={len(rivers)})"
    ),

    Line2D(
        [0], [0],
        marker="o",
        ls="None",
        mfc=COLORS["spring"],
        mec="k",
        label=f"Spring (n={len(springs)})"
    ),

    Line2D(
        [0], [0],
        marker="s",
        ls="None",
        mfc="white",
        mec="k",
        label="Monthly precipitation"
    ),

    monthly_mwl2,
    apr_sep_mwl2,
    oct_mar_mwl2,
    river_fit,
]

ax2.legend(
    handles=handles2,
    loc="upper left",
    fontsize=8,
    frameon=True
)

# ==================================================
# PANEL LABELS
# ==================================================

ax1.text(
    0.97, 0.94,
    "A.",
    transform=ax1.transAxes,
    ha="right",
    va="bottom",
    fontsize=14,
    fontweight="bold"
)

ax2.text(
    0.97, 0.94,
    "B.",
    transform=ax2.transAxes,
    ha="right",
    va="bottom",
    fontsize=14,
    fontweight="bold"
)

# ==================================================
# AXES
# ==================================================

ax1.set_xlabel(r'$\delta^{18}$O (‰ VSMOW)')
ax2.set_xlabel(r'$\delta^{18}$O (‰ VSMOW)')

ax1.set_ylabel(r'$\delta^{2}$H (‰ VSMOW)')
ax2.set_ylabel("")

ax2.tick_params(labelleft=False)

xmin = pd.concat([w.d18O, m.d18O_w]).min() - 0.4
xmax = pd.concat([w.d18O, m.d18O_w]).max() + 0.4

ax1.set_xlim(xmin, xmax)
ax2.set_xlim(xmin, xmax)

# ==================================================
# SAVE
# ==================================================

fig.savefig(
    "SitkaSound_WaterLines_TwoPanel.png",
    dpi=600,
    bbox_inches="tight"
)


fig.savefig(
    "SitkaSound_WaterLines_TwoPanel.pdf",bbox_inches='tight',pad_inches=.05)

# # calculate leverage for each individual sample
# xbar = surface_matched["d18O"].mean()

# surface_matched["leverage"] = (
#     (surface_matched["d18O"] - xbar)**2 /
#     ((surface_matched["d18O"] - xbar)**2).sum()
# )

# print(
#     surface_matched.sort_values(
#         "leverage",
#         ascending=False
#     )[
#         ["Lake_ID","d18O","d2H","leverage"]
#     ].head()
# )
