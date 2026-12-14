import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.stats import linregress
import calendar

df = pd.read_csv(
    "SEAK_WaterIsotopeDataset_20260929.csv",
    low_memory=False
)

for c in ["d18O", "d2H", "Longitude", "Precipitation (mm)"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

raw = (
    df["Collection_Date"]
    .astype(str)
    .str.extract(r"^(\d{1,2}/\d{1,2}/\d{2,4})")[0]
)

df["date"] = pd.to_datetime(raw, errors="coerce")
df["month"] = df["date"].dt.month

prec = df[
    (df["Longitude"] >= -141)
    & (df["Type"] == "Precipitation")
    & df["d18O"].notna()
    & df["d2H"].notna()
    & df["month"].notna()
].copy()

prec["Location_group"] = np.select(
    [
        prec["Site_Name"] == "SitkaSoundScienceCenter",
        prec["Site_Name"] == "MontanaCreekPrecipitation",
    ],
    [
        "Sitka",
        "Juneau",
    ],
    default="Outer coast",
)

sitka = prec[
    prec.Location_group == "Sitka"
].copy()

juneau = prec[
    prec.Location_group == "Juneau"
].copy()

outer = prec[
    prec.Location_group == "Outer coast"
].copy()

# ==========================
# MONTHLY AMOUNT-WEIGHTED DATA
# ==========================
sitka["season"] = np.where(
    sitka["month"].isin([4,5,6,7,8,9]),
    "Apr-Sep",
    "Oct-Mar"
)

monthly = []

for m, sub in sitka.groupby("month"):

    wt = sub["Precipitation (mm)"].fillna(0)

    if wt.sum() > 0:
        d18o_aw = np.average(sub["d18O"], weights=wt)
        d2h_aw  = np.average(sub["d2H"],  weights=wt)
    else:
        d18o_aw = sub["d18O"].mean()
        d2h_aw  = sub["d2H"].mean()

    monthly.append({
        "month": m,
        "d18O_aw": d18o_aw,
        "d2H_aw": d2h_aw,
        "d18O_sd": sub["d18O"].std(),
        "d2H_sd": sub["d2H"].std(),
        "ppt": wt.sum()
    })

monthly = pd.DataFrame(monthly)


# ==================================================
# EVENT-BASED MWLs FOR LEFT PANEL
# ==================================================

fits = {}

for name, sub in [
    ("Sitka", sitka),
    ("Juneau", juneau),
]:
    fits[name] = linregress(
        sub.d18O,
        sub.d2H
    )

# ==================================================
# MWLs FOR RIGHT PANEL
# ==================================================

# event MWL
fit_event = linregress(
    sitka["d18O"],
    sitka["d2H"]
)

# monthly MWL
fit_monthly = linregress(
    monthly["d18O_aw"],
    monthly["d2H_aw"]
)

# seasonal MWLs
warm = monthly[
    monthly["month"].isin([4,5,6,7,8,9])
]

cool = monthly[
    monthly["month"].isin([10,11,12,1,2,3])
]

fit_warm = linregress(
    warm["d18O_aw"],
    warm["d2H_aw"]
)

fit_cool = linregress(
    cool["d18O_aw"],
    cool["d2H_aw"]
)
# ==================================================
# MONTH COLOR PALETTE
# Oct-Mar = cool colors
# Apr-Sep = warm colors
# ==================================================

month_colors = [

    # Jan-Mar
    "#2166ac",
    "#4393c3",
    "#92c5de",

    # Apr-Sep
    "#ffff66",  # Apr
    "#fee08b",  # May
    "#fdb863",  # Jun
    "#f46d43",  # Jul
    "#d93a0e",  # Aug
    "#b30000",  # Sep

    # Oct-Dec
    "#66bd63",
    "#4dac26",
    "#1a9850",
]

cmap = ListedColormap(month_colors)
norm = BoundaryNorm(
    np.arange(0.5, 13.5, 1),
    cmap.N
)

# ==================================================
# FIGURE
# ==================================================

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(15,7),
    sharey=True
)

plt.subplots_adjust(
    wspace=0.08,
    right=0.86
)

markers = {
    "Sitka": "s",
    "Juneau": "P",
    "Outer coast": "o",
}

for grp in [
    "Sitka",
    "Juneau",
    "Outer coast",
]:
    sub = prec[
        prec.Location_group == grp
    ]

    ax1.scatter(
        sub.d18O,
        sub.d2H,
        c=sub.month,
        cmap=cmap,
        norm=norm,
        s=24,
        marker=markers[grp],
        alpha=0.7,
        edgecolors="k",
        linewidths=0.25,
        zorder=3,
    )


ax2.scatter(
    sitka["d18O"],
    sitka["d2H"],
    c=sitka["month"],
    cmap=cmap,
    norm=norm,
    marker="s",
    s=24,
    alpha=0.7,
    edgecolors="k",
    linewidths=0.25,
    zorder=2
)

for _, r in monthly.iterrows():

    ax2.errorbar(
        r["d18O_aw"],
        r["d2H_aw"],
        xerr=r["d18O_sd"],
        yerr=r["d2H_sd"],
        fmt="none",
        ecolor="0.55",
        lw=1,
        capsize=2,
        alpha=0.8,
        zorder=1
    )

    ax2.scatter(
        r["d18O_aw"],
        r["d2H_aw"],
        c=[r["month"]],
        cmap=cmap,
        norm=norm,
        marker="s",
        s=90,
        edgecolor="k",
        linewidth=1,
        zorder=5
    )
# ==================================================
# MWLs
# ==================================================

x = np.linspace(
    prec.d18O.min() - 0.5,
    prec.d18O.max() + 0.5,
    300,
)

ss = fits["Sitka"]
js = fits["Juneau"]

ax1.plot(
    x,
    ss.intercept + ss.slope * x,
    color="black",
    lw=2,
    zorder=4,
    label="Sitka event MWL",
)

ax1.plot(
    x,
    js.intercept + js.slope * x,
    color="black",
    ls=":",
    lw=2,
    zorder=4,
    label="Juneau event MWL",
)

ax1.plot(
    x,
    8 * x + 10,
    color="0.5",
    ls="-.",
    lw=1.5,
    zorder=2,
    label="GMWL",
)

x2 = np.linspace(
    sitka["d18O"].min()-1,
    sitka["d18O"].max()+1,
    400
)

ax2.plot(
    x2,
    fit_event.intercept + fit_event.slope*x2,
    color="black",
    lw=2.2,
    label="Sitka event MWL"
)

ax2.plot(
    x2,
    fit_monthly.intercept + fit_monthly.slope*x2,
    color="black",
    ls="--",
    lw=2.2,
    label="Sitka monthly MWL"
)

ax2.plot(
    x2,
    fit_warm.intercept + fit_warm.slope*x2,
    color="#f46d43",
    lw=2.4,
    label="Apr-Sep MWL"
)

ax2.plot(
    x2,
    fit_cool.intercept + fit_cool.slope*x2,
    color="#2166ac",
    lw=2.4,
    label="Oct-Mar MWL"
)

ax2.plot(
    x2,
    8*x2 + 10,
    color="0.45",
    ls="-.",
    lw=1.5
)
# ==================================================
# EQUATION BOX
# ==================================================

label = (
    f"Sitka event MWL: δ²H = {ss.slope:.2f}δ¹⁸O {ss.intercept:+.2f}\n"
    f"n = {len(sitka)}, R² = {ss.rvalue**2:.2f}\n\n"
    f"Juneau event MWL: δ²H = {js.slope:.2f}δ¹⁸O {js.intercept:+.2f}\n"
    f"n = {len(juneau)}, R² = {js.rvalue**2:.2f}\n\n"
    "GMWL: δ²H = 8δ¹⁸O + 10"
)

ax1.text(
    0.03,
    0.98,
    label,
    transform=ax1.transAxes,
    va="top",
    ha="left",
    fontsize=8.5,
    # bbox=dict(
    #     facecolor="white",
    #     alpha=0.84,
    #     edgecolor="none",
    #     pad=3,
    # ),
    zorder=10,
)

eq = (
    f"Sitka event MWL: δ²H = {fit_event.slope:.2f}δ¹⁸O "
    f"{fit_event.intercept:+.2f}\n"
    f"n = {len(sitka)}, R² = {fit_event.rvalue**2:.2f}\n\n"

    f"Sitka monthly MWL: δ²H = {fit_monthly.slope:.2f}δ¹⁸O "
    f"{fit_monthly.intercept:+.2f}\n"
    f"n = {len(monthly)} months, "
    f"R² = {fit_monthly.rvalue**2:.2f}\n\n"

    f"Apr-Sep MWL: δ²H = {fit_warm.slope:.2f}δ¹⁸O "
    f"{fit_warm.intercept:+.2f}\n"
    f"n = {len(warm)} months, "
    f"R² = {fit_warm.rvalue**2:.2f}\n\n"

    f"Oct-Mar MWL: δ²H = {fit_cool.slope:.2f}δ¹⁸O "
    f"{fit_cool.intercept:+.2f}\n"
    f"n = {len(cool)} months, "
    f"R² = {fit_cool.rvalue**2:.2f}\n\n"

    "GMWL: δ²H = 8δ¹⁸O + 10"
)

ax2.text(
    0.03,
    0.98,
    eq,
    transform=ax2.transAxes,
    va="top",
    fontsize=8.5,
    # bbox=dict(
    #     facecolor="white",
    #     alpha=0.85,
    #     edgecolor="none"
    # )
)
# ==================================================
# AXES
# ==================================================

ax1.set_xlabel(
    r"$\delta^{18}$O (‰ VSMOW)"
)

ax1.set_ylabel(
    r"$\delta^{2}$H (‰ VSMOW)"
)

# ax.set_title(
#     "Precipitation isotopes"
# )

#ax1.grid(False)

# ==================================================
# LEGEND
# ==================================================

counts = prec.Location_group.value_counts().to_dict()

handles = [

    Line2D(
        [0], [0],
        marker="s",
        color="none",
        markerfacecolor=".65",
        markeredgecolor="k",
        markersize=5.5,
        label=f"Sitka events (n={counts.get('Sitka',0)})",
    ),

    Line2D(
        [0], [0],
        marker="P",
        color="none",
        markerfacecolor=".65",
        markeredgecolor="k",
        markersize=6,
        label=f"Juneau events (n={counts.get('Juneau',0)})",
    ),

    Line2D(
        [0], [0],
        marker="o",
        color="none",
        markerfacecolor=".65",
        markeredgecolor="k",
        markersize=5.5,
        label=f"Outer coast events (n={counts.get('Outer coast',0)})",
    ),

    Line2D(
        [0], [0],
        color="black",
        lw=2,
        label="Sitka event MWL",
    ),

    Line2D(
        [0], [0],
        color="black",
        ls=":",
        lw=2,
        label="Juneau event MWL",
    ),

    Line2D(
        [0], [0],
        color="0.5",
        ls="-.",
        lw=1.5,
        label="GMWL",
    ),
]

ax1.legend(
    handles=handles,
    loc="lower right",
    fontsize=8,
    frameon=True,
)

right_handles = [
    Line2D(
        [0], [0],
        marker="s",
        color="none",
        markerfacecolor=".7",
        markeredgecolor="0.5",
        markersize=5.5,
        label=f"Sitka events (n={len(sitka)})"
    ),
    Line2D(
        [0], [0],
        marker="s",
        color="none",
        markerfacecolor="white",
        markeredgecolor="k",
        markersize=9,
        label="Monthly amount-weighted mean ±1 SD"
    ),
    Line2D(
        [0], [0],
        color="black",
        lw=2.2,
        label="Sitka event MWL"
    ),
    Line2D(
        [0], [0],
        color="black",
        ls="--",
        lw=2.2,
        label="Sitka monthly MWL"
    ),
    Line2D(
        [0], [0],
        color="#f46d43",
        lw=2.4,
        label="Apr-Sep MWL"
    ),
    Line2D(
        [0], [0],
        color="#2166ac",
        lw=2.4,
        label="Oct-Mar MWL"
    ),
    Line2D(
        [0], [0],
        color="0.45",
        ls="-.",
        lw=1.5,
        label="GMWL"
    ),
]

ax2.legend(
    handles=right_handles,
    loc="lower right",
    fontsize=8,
    frameon=True,
)
# ==================================================
# COLORBAR
# ==================================================

fig.subplots_adjust(right=0.81)

cax = fig.add_axes(
    [0.845, 0.18, 0.028, 0.64]
)

sm = plt.cm.ScalarMappable(
    norm=norm,
    cmap=cmap
)

sm.set_array([])

cb = fig.colorbar(
    sm,
    cax=cax,
    ticks=np.arange(1, 13),
    boundaries=np.arange(0.5, 13.5, 1),
    spacing="uniform",
)

cb.ax.set_yticklabels(
    [calendar.month_abbr[i] for i in range(1, 13)]
)

cb.set_label(
    "Precipitation month"
)

cb.ax.invert_yaxis()

ax1.set_xlabel(r"$\delta^{18}$O (‰ VSMOW)")
ax2.set_xlabel(r"$\delta^{18}$O (‰ VSMOW)")

ax1.set_ylabel(r"$\delta^{2}$H (‰ VSMOW)")

ax1.grid(False)
ax2.grid(False)

ax1.text(
    0.98, 0.99,
    "A.",
    transform=ax1.transAxes,
    ha="right",
    va="top",
    fontsize=16,
    fontweight="bold"
)

ax2.text(
    0.98, 0.99,
    "B.",
    transform=ax2.transAxes,
    ha="right",
    va="top",
    fontsize=16,
    fontweight="bold"
)
# ==================================================
# SAVE
# ==================================================

fig.savefig(
    "precipitation_isotopes_TwoPanel.png",
    dpi=600,
    bbox_inches="tight",
)

fig.savefig(
    "precipitation_isotopes_TwoPanel.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print(
    f"Sitka events {len(sitka)}; "
    f"Juneau {len(juneau)}; "
    f"Outer coast {len(outer)}"
)

print(
    f"Sitka event MWL "
    f"{ss.slope:.4f}, "
    f"{ss.intercept:.4f}, "
    f"R2={ss.rvalue**2:.4f}"
)

print(
    f"Juneau event MWL "
    f"{js.slope:.4f}, "
    f"{js.intercept:.4f}, "
    f"R2={js.rvalue**2:.4f}"
)
