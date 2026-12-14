from pathlib import Path
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
CSV = HERE / "SEAK_WaterIsotopeDataset_20260929.csv"
LAND = HERE / "ne_10m_land.shp"
COAST = HERE / "ne_10m_coastline.shp"
MINOR = HERE / "ne_10m_minor_islands.shp"
BOUNDS = (-137.5, -130, 54.5, 59.9) #these are bounds for all of seak
#BOUNDS = (-136, -134.5, 56, 57.5) #these are bounds for just baranof island
#BOUNDS = (-136, -135, 56.8, 57.2) #these are bounds for just sitka sound
TYPE_ORDER = ["River_or_stream", "Lake_or_pond", "Spring", "Ground", "Ocean", "Tap", "Precipitation", "GlacierIce", "Glacier ice"]
TYPE_LABELS = {"River_or_stream":"River / stream","Lake_or_pond":"Lake / pond","Spring":"Spring","Ground":"Groundwater","Ocean":"Ocean","Tap":"Tap","Precipitation":"Precipitation","GlacierIce":"Glacier ice","Glacier ice":"Glacier ice (iceberg)"}
MARKERS = {"River_or_stream":"o","Lake_or_pond":"s","Spring":"^","Ground":"D","Ocean":"v","Tap":"P","Precipitation":"X","GlacierIce":"h","Glacier ice":"<"}
BOUNDARIES = HERE / "ne_10m_admin_0_countries.shp"

df = pd.read_csv(CSV, low_memory=False)
for c in ["Longitude","Latitude","Depth_meters","d18O","d2H"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["dxs"] = df["d2H"] - 8*df["d18O"]
d = df[df["Longitude"].between(BOUNDS[0],BOUNDS[1]) & df["Latitude"].between(BOUNDS[2],BOUNDS[3]) & df["d18O"].notna() & df["d2H"].notna()].copy()
d = d[(~d["Type"].eq("Lake_or_pond")) | d["Depth_meters"].between(0,1)].copy()
site = d.groupby(["Type","Site_Name"],dropna=False,as_index=False).agg(Longitude=("Longitude","mean"),Latitude=("Latitude","mean"),d18O=("d18O","mean"),d2H=("d2H","mean"),dxs=("dxs","mean"),total_samples=("Site_Name","size"),proglacial=("Type_Detail",lambda x:x.eq("Proglacial").any()))
counts = site.groupby("Type").agg(locations=("Site_Name","size"),samples=("total_samples","sum")).reset_index()
lookup = counts.set_index("Type").to_dict("index")

if not LAND.exists():
    raise FileNotFoundError(f"Missing {LAND.name}; place Natural Earth shapefile components beside this script.")
land=gpd.read_file(LAND,bbox=BOUNDS)
coast=gpd.read_file(COAST,bbox=BOUNDS) if COAST.exists() else None
minor=gpd.read_file(MINOR,bbox=BOUNDS) if MINOR.exists() else None
borders = (
    gpd.read_file(BOUNDARIES, bbox=BOUNDS)
    if BOUNDARIES.exists()
    else None
)
fig,axes=plt.subplots(1,2,figsize=(10,8),sharex=True,sharey=True)
settings=[("d18O",r"Site-mean $\delta^{18}$O","viridis",r"$\delta^{18}$O (‰ VSMOW)"),("dxs","Site-mean deuterium excess","plasma","Deuterium excess (‰)")]
nonprog=site[~site["proglacial"]]
norms={col:Normalize(nonprog[col].min(),nonprog[col].max()) for col,*_ in settings}
for ax,(col,title,cmap,cbar_label) in zip(axes,settings):
    ax.set_facecolor("#eaf3f8"); land.plot(ax=ax,color="#eeeeea",edgecolor="0.55",linewidth=.45,zorder=1)
    if minor is not None: minor.plot(ax=ax,color="#eeeeea",edgecolor="0.55",linewidth=.35,zorder=1)
    if coast is not None: coast.plot(ax=ax,color="none",edgecolor="0.35",linewidth=.55,zorder=2)
    if borders is not None:
        borders.plot(
            ax=ax,
            color="none",
            edgecolor="0.35",
            linewidth=0.55,
            linestyle="-",
         zorder=2
        )
    # Pass 1: ALL proglacial sites underneath everything else.
    for typ in TYPE_ORDER:
        q=site[site["Type"].eq(typ) & site["proglacial"]]
        if not q.empty:
            ax.scatter(q.Longitude,q.Latitude,c="#999999",s=62,marker=MARKERS[typ],edgecolors="black",linewidths=.5,zorder=3)
    # Pass 2: ALL non-proglacial sites above the proglacial layer.
    for typ in TYPE_ORDER:
        q=site[site["Type"].eq(typ) & ~site["proglacial"]]
        if not q.empty:
            ax.scatter(q.Longitude,q.Latitude,c=q[col],cmap=cmap,norm=norms[col],s=62,marker=MARKERS[typ],edgecolors="black",linewidths=.5,zorder=5)
    sm=plt.cm.ScalarMappable(norm=norms[col],cmap=cmap); sm.set_array([])
    # Same visual colorbar size, now inset inside the lower-left corner of each map.
    # [left, bottom, width, height] are in axes-relative coordinates.
    cax = ax.inset_axes([0.045, 0.055, 0.05, 0.5])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=7, length=2.5)
    cb.set_label(cbar_label + " (nonglacial)", fontsize=8)
    ax.set_title(title); ax.set_xlim(BOUNDS[0],BOUNDS[1]); ax.set_ylim(BOUNDS[2],BOUNDS[3]); ax.set_xlabel("Longitude (°E)", fontsize=12); ax.grid(alpha=.18,zorder=0); ax.set_aspect(1/.54)

# Y-axis labels
axes[0].set_ylabel("Latitude (°N)", fontsize=12)
axes[1].set_ylabel("")
axes[1].yaxis.label.set_visible(False)

# Panel labels in upper-left corners
for ax, label in zip(axes, ['A.', 'B.']):
    ax.text(
        0.02, 0.98, label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight='bold',
        ha='left',
        va='top',
        zorder=20
    )

# Country labels near USA–Canada border
for ax in axes:
    ax.text(
        -132.45, 57.3, 'CANADA',
        fontsize=8, fontweight='bold',
        ha='center', va='bottom',
        color='black', zorder=20, rotation=-60
    )

    ax.text(
        -132.7, 57.6, 'USA',
        fontsize=8, fontweight='bold',
        ha='center', va='top',
        color='black', zorder=20, rotation=-60
    )

from mpl_toolkits.axes_grid1.inset_locator import inset_axes
#from matplotlib.patches import Rectangle
import geopandas as gpd
from shapely.geometry import box

# Sitka Sound box
sitka_area = gpd.GeoDataFrame(
    geometry=[box(-136.0, 56.8, -135.0, 57.2)],
    crs="EPSG:4326"
)

# plot on both main panels
for ax in [axes[0], axes[1]]:
    sitka_area.boundary.plot(
        ax=ax,
        color="blue",
        linewidth=1.5,
        zorder=10
    )

# ------------------------------------
# Alaska inset (EPSG:3338)
# ------------------------------------

xmin, xmax, ymin, ymax = BOUNDS

axins = inset_axes(
    axes[1],
    width="50%",
    height="50%",
    bbox_to_anchor=(0.51, 0.2, .95, 1),
    bbox_transform=axes[1].transAxes,
    loc="upper left"
)

# ------------------------------------
# Load and project USA
# ------------------------------------

world = gpd.read_file(
    "ne_10m_admin_0_countries.shp"
)

usa = world[
    world["ADMIN"] == "United States of America"
].to_crs("EPSG:3338")

# ------------------------------------
# Create projected SEAK box
# ------------------------------------

study_area = gpd.GeoDataFrame(
    geometry=[box(xmin, ymin, xmax, ymax)],
    crs="EPSG:4326"
).to_crs("EPSG:3338")

study_area2 = gpd.GeoDataFrame(
    geometry=[box(-141, 54.45, -130, 60.30)],
    crs="EPSG:4326"
).to_crs("EPSG:3338")

# ------------------------------------
# Plot
# ------------------------------------

usa.plot(
    ax=axins,
    facecolor="gray",
    edgecolor="black",
    linewidth=0.6
)

study_area.boundary.plot(
    ax=axins,
    color="red",
    linewidth=1
)

study_area2.boundary.plot(
    ax=axins,
    color="red",
    linewidth=1.5
)
# ------------------------------------
# Zoom to Alaska only
# ------------------------------------

axins.set_xlim(-1.9e6, 1.6e6)
axins.set_ylim(3.5e5, 3.5e6)

# ------------------------------------
# Formatting
# ------------------------------------

axins.set_xticks([])
axins.set_yticks([])

for spine in axins.spines.values():
    spine.set_visible(False)

axins.set_facecolor("none")
axins.set_xlabel("")
axins.set_ylabel("")
# ------------------------------------
# format
# ------------------------------------


for spine in axins.spines.values():
    spine.set_linewidth(0.8)

handles=[]
for typ in TYPE_ORDER:
    if typ in lookup:
        c=lookup[typ]; handles.append(Line2D([0],[0],marker=MARKERS[typ],ls="None",mfc="white",mec="black",markersize=7,label=f"{TYPE_LABELS[typ]}: {c['locations']} locations, {c['samples']} samples"))
if site.proglacial.any(): handles.append(Line2D([0],[0],marker="o",ls="None",mfc="#999999",mec="black",markersize=7,label="Proglacial: gray fill (plotted beneath other sites)"))
fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.02),ncol=3,fontsize=9,frameon=True,handletextpad=.6,columnspacing=1.4,borderpad=.6)
fig.subplots_adjust(left=.035,right=.985,top=.95,bottom=.175,wspace=.015)
site.to_csv(HERE/"all_sample_types_site_means.csv",index=False)
counts.to_csv(HERE/"all_sample_types_map_counts.csv",index=False)

fig.savefig(
    "map_all_site_means_natural_earth_inset_colorbars.png",
    dpi=600,
    bbox_inches="tight",
)

fig.savefig(
    "map_all_site_means_natural_earth_inset_colorbars.pdf",bbox_inches='tight',pad_inches=.05)
