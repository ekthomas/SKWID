import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.lines import Line2D

# ==========================================================
# FILES
# ==========================================================

lake_file = "multiyear_lakes_all_depths_plot_data.csv"
ppt_file = "Sitka_monthly_amount_weighted_isotopes_with_uncertainty.csv"

# ==========================================================
# LOAD LAKE DATA
# ==========================================================

df = pd.read_csv(
    lake_file,
    low_memory=False
)

for c in [
    "d18O",
    "d2H",
    "Depth_meters",
    "Collection_Year"
]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["dxs"] = df["d2H"] - 8 * df["d18O"]

# ==========================================================
# TARGET LAKES
# ==========================================================

sel = df.copy()
lake_ids = [
    "BeaverLakeSitka",
    "HeartLakeSitka",
    "KaelkePondSitka",
    "RedoubtLakeSitka",
    "SwanLakeSitka",
    "ThimbleberryLakeSitka"
]

lake_names = {
    "BeaverLakeSitka": "Beaver Lake",
    "HeartLakeSitka": "Heart Lake",
    "KaelkePondSitka": "Kaelke Pond",
    "RedoubtLakeSitka": "Redoubt Lake",
    "SwanLakeSitka": "Swan Lake",
    "ThimbleberryLakeSitka": "Thimbleberry Lake"
}

colors = {
    "BeaverLakeSitka": "#1f77b4",
    "HeartLakeSitka": "#ff7f0e",
    "KaelkePondSitka": "#2ca02c",
    "RedoubtLakeSitka": "#d62728",
    "SwanLakeSitka": "#9467bd",
    "ThimbleberryLakeSitka": "#8c564b"
}

# ==========================================================
# DATES
# ==========================================================

raw_dates = (
    sel["Collection_Date"]
    .astype(str)
    .str.extract(r"(^\d+/\d+/\d+)")[0]
)

sel["date"] = pd.to_datetime(
    raw_dates,
    format="%m/%d/%y",
    errors="coerce"
)
# ==========================================================
# PLOT DATE
# ==========================================================

sel["plot_date"] = pd.to_datetime(
    dict(
        year=2024,
        month=sel["date"].dt.month,
        day=sel["date"].dt.day
    )
)

# ==========================================================
# PRECIPITATION FILE
# ==========================================================

ppt = pd.read_csv(ppt_file)

month_dates = {
    5: pd.Timestamp("2024-05-16"),
    6: pd.Timestamp("2024-06-15"),
    7: pd.Timestamp("2024-07-16"),
    8: pd.Timestamp("2024-08-16")
}

ppt = ppt[
    ppt["month"].isin(month_dates)
].copy()

ppt["plot_date"] = ppt["month"].map(month_dates)

ppt_err = ppt[
    ppt["month"].isin([6, 7])
].copy()

# ==========================================================
# YEARS / MARKERS
# ==========================================================

year_marker = {
    2021: "o",
    2024: "s",
    2025: "^",
    2026: "D"
}

years = sorted(year_marker.keys())


print(
    sel.groupby(
        "collectionLocation_MultipleYears"
    ).size()
)
# ==========================================================
# FIGURE
# ==========================================================

fig, axs = plt.subplots(
    2,
    6,
    figsize=(16, 5.8),
    sharex=True,
    sharey="row"
)

fig.subplots_adjust(
    left=0.06,
    right=0.99,
    bottom=0.18,
    top=0.90,
    wspace=0.06,
    hspace=0.08
)

# ==========================================================
# PANELS
# ==========================================================
lake_order = lake_ids

for col, lake in enumerate(lake_order):

    q = sel[
        sel["collectionLocation_MultipleYears"] == lake
    ]

    for row, (
        var,
        ylabel,
        ppt_mean,
        ppt_se
    ) in enumerate(
        [
            (
                "d18O",
                r"$\delta^{18}O$ (‰ VSMOW)",
                "d18O_w",
                "d18O_wSE",
            ),
            (
                "dxs",
                "Deuterium excess (‰)",
                "dxs_w",
                "dxs_wSE",
            ),
        ]
    ):

        ax = axs[row, col]

        ax.set_facecolor("white")

        # -------------------------------------
        # lake samples
        # -------------------------------------

        for _, r in q.iterrows():

            # surface = filled
            if r["Depth_meters"] <= 1:

                face = colors[lake]
                edge = "black"
                lw = 1.1

            # subsurface = white fill
            else:

                face = "white"
                edge = colors[lake]
                lw = 1.7

            ax.scatter(
                r["plot_date"],
                r[var],
                marker=year_marker[
                    int(r["Collection_Year"])
                ],
                s=90,
                facecolor=face,
                edgecolor=edge,
                linewidth=lw,
                zorder=4
            )

        # -------------------------------------
        # precipitation reference
        # -------------------------------------

        ax.plot(
            ppt["plot_date"],
            ppt[ppt_mean],
            color="black",
            lw=1.1,
            zorder=2
        )

        ax.errorbar(
            ppt_err["plot_date"],
            ppt_err[ppt_mean],
            yerr=ppt_err[ppt_se],
            fmt="s",
            ms=6,
            mfc="white",
            mec="black",
            mew=1.2,
            ecolor="black",
            elinewidth=1,
            capsize=2,
            zorder=3
        )

        ax.grid(False)

        ax.set_xlim(
            pd.Timestamp("2024-06-13"),
            pd.Timestamp("2024-07-31")
        )

        ax.xaxis.set_major_locator(
            mdates.DayLocator(interval=10)
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%b %d")
        )

        if col == 0:
            ax.set_ylabel(ylabel),
            fontsize=12

        if row == 0:

            ax.set_title(
                lake_names[lake],
                color=colors[lake],
                fontweight="bold",
                fontsize=12
            )

            ax.tick_params(
                labelbottom=False
            )

        else:

            plt.setp(
                ax.get_xticklabels(),
                rotation=55,
                ha="right",
                fontsize=8
            )

# ==========================================================
# COMMON Y AXES
# ==========================================================

all_o = np.r_[
    sel["d18O"].values,
    (ppt_err["d18O_w"] - ppt_err["d18O_wSE"]).values,
    (ppt_err["d18O_w"] + ppt_err["d18O_wSE"]).values,
]

axs[0, 0].set_ylim(
    all_o.min() - 0.4,
    all_o.max() + 0.6
)

all_d = np.r_[
    sel["dxs"].values,
    (ppt_err["dxs_w"] - ppt_err["dxs_wSE"]).values,
    (ppt_err["dxs_w"] + ppt_err["dxs_wSE"]).values,
]

axs[1, 0].set_ylim(
    all_d.min() - 0.5,
    all_d.max() + 0.6
)

# ==========================================================
# LABELS
# ==========================================================

fig.supxlabel(
    "Collection date",
    y=0.05,
    fontsize=12
)

# ==========================================================
# LEGEND
# ==========================================================

year_handles = [
    Line2D(
        [0],
        [0],
        marker=year_marker[y],
        ls="None",
        mfc="0.75",
        mec="black",
        markersize=7,
        label=str(y)
    )
    for y in years
]

depth_handles = [

    Line2D(
        [0],
        [0],
        marker="o",
        ls="None",
        mfc="0.75",
        mec="black",
        markersize=7,
        label="surface"
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        ls="None",
        mfc="white",
        mec="0.35",
        mew=1.7,
        markersize=7,
        label="subsurface"
    ),
]

ppt_handle = Line2D(
    [0],
    [0],
    marker="s",
    color="black",
    mfc="white",
    mec="black",
    lw=1.1,
    markersize=7,
    label="Sitka monthly precipitation mean ± SE"
)

fig.legend(
    handles=
    year_handles
    + depth_handles
    + [ppt_handle],
    loc="lower center",
    bbox_to_anchor=(0.75, -0.02),
    ncol=4,
    fontsize=8.5,
    frameon=True
)

# ==========================================================
# SAVE
# ==========================================================

fig.savefig(
    "multiyear_lakes_six_panels_all_depths.png",
    dpi=600,
    bbox_inches="tight"
)


fig.savefig(
    "multiyear_lakes_six_panels_all_depths.pdf",bbox_inches='tight',pad_inches=.05)


plt.close(fig)

print(
    "n samples =",
    len(sel)
)