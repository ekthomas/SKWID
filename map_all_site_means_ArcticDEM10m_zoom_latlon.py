"""Zoomed Sitka isotope maps using ArcticDEM 10 m, plotted in lon/lat degrees.

Place beside this script:
  SEAK_WaterIsotopeDataset_20260929.csv
  rasters_ArcticDEM10m.tar.gz
"""
from pathlib import Path
import tarfile, tempfile
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds, calculate_default_transform, reproject, Resampling
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, LightSource, LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.ticker import MultipleLocator

HERE=Path(__file__).resolve().parent
CSV=HERE/'SEAK_WaterIsotopeDataset_20260929.csv'
DEM_ARCHIVE=HERE/'rasters_ArcticDEM10m.tar.gz'
BOUNDS_LL=(-136.0,56.8,-135.0,57.2) # west,south,east,north
TYPE_ORDER=['River_or_stream','Lake_or_pond','Spring','Ground','Ocean','Tap','Precipitation','GlacierIce','Glacier ice']
TYPE_LABELS={'River_or_stream':'River / stream','Lake_or_pond':'Lake / pond','Spring':'Spring','Ground':'Groundwater','Ocean':'Ocean','Tap':'Tap','Precipitation':'Precipitation','GlacierIce':'Glacier ice','Glacier ice':'Glacier ice (iceberg)'}
MARKERS={'River_or_stream':'o','Lake_or_pond':'s','Spring':'^','Ground':'D','Ocean':'v','Tap':'P','Precipitation':'X','GlacierIce':'h','Glacier ice':'<'}

#define boundaries for inset map around Sitka
from shapely.geometry import box

# west, south, east, north
INSET_BOUNDS = (-135.37, 57.03, -135.17, 57.07)

inset_box = gpd.GeoDataFrame(
    geometry=[box(*INSET_BOUNDS)],
    crs="EPSG:4326"
)

df=pd.read_csv(CSV,low_memory=False)
for c in ['Longitude','Latitude','Depth_meters','d18O','d2H']:
    df[c]=pd.to_numeric(df[c],errors='coerce')
df['dxs']=df.d2H-8*df.d18O
west,south,east,north=BOUNDS_LL
d=df[df.Longitude.between(west,east)&df.Latitude.between(south,north)&df.d18O.notna()&df.d2H.notna()].copy()
d=d[(~d.Type.eq('Lake_or_pond'))|d.Depth_meters.between(0,1)].copy()
site=d.groupby(['Type','Site_Name'],dropna=False,as_index=False).agg(Longitude=('Longitude','mean'),Latitude=('Latitude','mean'),d18O=('d18O','mean'),d2H=('d2H','mean'),dxs=('dxs','mean'),total_samples=('Site_Name','size'),proglacial=('Type_Detail',lambda x:x.eq('Proglacial').any()))
counts=site.groupby('Type').agg(locations=('Site_Name','size'),samples=('total_samples','sum')).reset_index(); lookup=counts.set_index('Type').to_dict('index')

if not DEM_ARCHIVE.exists(): raise FileNotFoundError(f'Missing {DEM_ARCHIVE.name}')
with tempfile.TemporaryDirectory(prefix='arcticdem_') as td:
    td=Path(td)
    with tarfile.open(DEM_ARCHIVE,'r:gz') as tar:
        members=[m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(('.tif','.tiff'))]
        if not members: raise RuntimeError('No GeoTIFFs found in DEM archive.')
        tar.extractall(td,members=members)
    paths=sorted(list(td.rglob('*.tif'))+list(td.rglob('*.tiff')))
    srcs=[]
    for path in paths:
        src=rasterio.open(path)
        if src.crs is None: src.close(); continue
        b=transform_bounds(src.crs,'EPSG:4326',*src.bounds,densify_pts=21)
        if not (b[2]<west or b[0]>east or b[3]<south or b[1]>north): srcs.append(src)
        else: src.close()
    if not srcs: raise RuntimeError('No DEM raster intersects requested bounds.')
    dem_crs=srcs[0].crs
    bounds_native=transform_bounds('EPSG:4326',dem_crs,west,south,east,north,densify_pts=21)
    mosaic,src_transform=merge(srcs,bounds=bounds_native,nodata=np.nan)
    for src in srcs: src.close()
    src_dem=mosaic[0].astype('float32'); src_dem[~np.isfinite(src_dem)]=np.nan

    # Reproject/crop DEM to geographic coordinates so axes can be longitude/latitude.
    src_h,src_w=src_dem.shape
    dst_transform,dst_w,dst_h=calculate_default_transform(dem_crs,'EPSG:4326',src_w,src_h,*bounds_native,dst_width=src_w,dst_height=src_h)
    dem_ll=np.full((dst_h,dst_w),np.nan,dtype='float32')
    reproject(source=src_dem,destination=dem_ll,src_transform=src_transform,src_crs=dem_crs,dst_transform=dst_transform,dst_crs='EPSG:4326',src_nodata=np.nan,dst_nodata=np.nan,resampling=Resampling.bilinear)
    # Force map to exact requested geographic limits.
    extent=[west,east,south,north]
    finite=dem_ll[np.isfinite(dem_ll)]
    vmin,vmax=np.nanpercentile(finite,[2,98])

    # Shaded terrain RGB with sea level light blue and positive land grayscale.
    # Water / <=0 m is light blue; positive terrain intensity is derived from hillshade.
    dy_m=111320.0*(north-south)/max(dst_h-1,1)
    meanlat=(south+north)/2
    dx_m=111320.0*np.cos(np.deg2rad(meanlat))*(east-west)/max(dst_w-1,1)
    filled=np.where(np.isfinite(dem_ll),dem_ll,0)
    hs=LightSource(azdeg=315,altdeg=42).hillshade(filled,vert_exag=1.2,dx=dx_m,dy=dy_m)
    rgb=np.ones((dst_h,dst_w,4),float)
    rgb[:,:,:3]=np.stack([hs,hs,hs],axis=-1)
    rgb[:,:,3]=np.isfinite(dem_ll)
    water=(dem_ll<=3)&np.isfinite(dem_ll)
    rgb[water,:3]=np.array([0.72,0.86,0.94])

    # Elevation scale: exactly 0 m light blue, all elevation >0 transitions through grayscale.
    # The tiny breakpoint immediately above zero makes the land portion grayscale.
    elev_cmap=LinearSegmentedColormap.from_list('sea_gray',[(0.001,'#b8dceb'),(0.002,'#f2f2f2'),(0.35,'#c7c7c7'),(0.7,'#7f7f7f'),(1.0,'#252525')])
    elev_norm=Normalize(vmin=0,vmax=max(vmax,1))

    nonprog=site[~site.proglacial]
    norms={'d18O':Normalize(nonprog.d18O.min(),nonprog.d18O.max()),'dxs':Normalize(nonprog.dxs.min(),nonprog.dxs.max())}
    settings=[('d18O',r'Site-mean $\delta^{18}$O','viridis',r'$\delta^{18}$O (‰ VSMOW)'),('dxs','Site-mean deuterium excess','plasma','Deuterium excess (‰)')]
    fig,axes=plt.subplots(1,2,figsize=(13,6.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.07,right=.985,top=.94,bottom=.18,wspace=.06)
    for ax,(col,title,cmap,cbar_label) in zip(axes,settings):
        ax.imshow(rgb,extent=extent,origin='upper',zorder=0,aspect='auto')
        # proglacial first
        for typ in TYPE_ORDER:
            q=site[site.Type.eq(typ)&site.proglacial]
            if not q.empty: ax.scatter(q.Longitude,q.Latitude,c='#999999',s=66,marker=MARKERS[typ],edgecolors='black',linewidths=.55,zorder=3)
        for typ in TYPE_ORDER:
            q=site[site.Type.eq(typ)&~site.proglacial]
            if not q.empty: ax.scatter(q.Longitude,q.Latitude,c=q[col],cmap=cmap,norm=norms[col],s=66,marker=MARKERS[typ],edgecolors='black',linewidths=.55,zorder=5)
        ax.set_xlim(west,east); ax.set_ylim(south,north)
        # Correct geographic visual aspect while keeping longitude on x, latitude on y.
        ax.set_aspect(1/np.cos(np.deg2rad(meanlat)))
        ax.set_title(title); ax.set_xlabel('Longitude (°W)')
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x,pos:f'{abs(x):.1f}°W'))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,pos:f'{y:.1f}°N'))

        #labels for locations on the map
        ax.text(-135.24, 57.15, 'Baranof Island',
        fontsize=9, weight='bold',
        ha='center', zorder=20)
        
        ax.text(-135.54, 56.822, 'Biorka\nIsland',
        fontsize=9,weight='bold',
        ha='center', zorder=20)
        
        ax.text(-135.67, 57.09, 'Kruzof Island',
        fontsize=9,weight='bold',
        ha='center', zorder=20)

        ax.text(-135.27, 56.883, 'Redoubt Lake',
        fontsize=8,
        fontstyle='italic',
        color='blue',rotation=29,
        zorder=20)
        
        ax.text(-135.44, 56.863, 'Goddard\nHot Springs',
        fontsize=8,fontstyle='italic',
        color='blue',
        zorder=20)
        
        # isotope colorbar upper left
        cax=inset_axes(ax,width='3.3%',height='30%',loc='upper left',
               bbox_to_anchor=(.035,-.04,1,1),
               bbox_transform=ax.transAxes,borderpad=0)
        sm=plt.cm.ScalarMappable(norm=norms[col],cmap=cmap); sm.set_array([]); cb=fig.colorbar(sm,cax=cax); cb.ax.tick_params(labelsize=7,length=2.5); cb.set_label(cbar_label,fontsize=8)
        # elevation colorbar lower right
        #ecax=inset_axes(ax,width='3.3%',height='34%',loc='lower right',bbox_to_anchor=(-.035,.055,1,1),bbox_transform=ax.transAxes,borderpad=0)
        #esm=plt.cm.ScalarMappable(norm=elev_norm,cmap=elev_cmap); esm.set_array([]); ecb=fig.colorbar(esm,cax=ecax); ecb.ax.tick_params(labelsize=7,length=2.5); ecb.set_label('Elevation (m)',fontsize=8)

        for ax in [axes[0], axes[1]]:
            inset_box.boundary.plot(
                ax=ax,
                color="red",
                linewidth=1.5,
                zorder=30
                )


    # Hide the left-most longitude label on the right panel
    for ax in axes:
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
    right_labels = axes[1].get_xticklabels()
    if right_labels:
        right_labels[0].set_visible(False)
    axes[0].set_ylabel('Latitude (°N)')
    axes[1].set_ylabel('')
    handles=[]
    for typ in TYPE_ORDER:
        if typ in lookup:
            c=lookup[typ]; handles.append(Line2D([0],[0],marker=MARKERS[typ],ls='None',mfc='white',mec='black',markersize=7,label=f"{TYPE_LABELS[typ]}: {c['locations']} locations, {c['samples']} samples"))
    if site.proglacial.any(): handles.append(Line2D([0],[0],marker='o',ls='None',mfc='#999999',mec='black',markersize=7,label='Proglacial: gray fill (plotted beneath other sites)'))




#     # Add zoom inset to the left plot #
# west, south, east, north
# ------------------------------------------------------------------
# Sitka inset map
# ------------------------------------------------------------------

# Red-box bounds shown on main maps
iw, isouth, ie, inorth = INSET_BOUNDS


zoomax = inset_axes(
    ax,
    width=3,
    height=1.2,
    bbox_to_anchor=(.54, .47),#, 1.5, 1.5),
    bbox_transform=ax.transAxes,
    borderpad=0
)

# Background imagery
zoomax.imshow(
    rgb,
    extent=extent,
    origin='upper',
    zorder=0
)

# Zoom extent
zoomax.set_xlim(iw, ie)
zoomax.set_ylim(isouth, inorth)
zoomax.set_aspect('auto')
# ------------------------------------------------------------
# Labels & dots
# ------------------------------------------------------------

lake_sites = [
    (-135.333, 57.054),  # Swan Lake
    (-135.312, 57.056),  # Kaelke Pond
    (-135.25, 57.041),  # Thimbleberry Lake
    (-135.237, 57.0485),  # Heart Lake
    (-135.194, 57.057),  # Beaver Lake
]

for lon, lat in lake_sites:
    zoomax.plot(
        lon,
        lat,
        marker='s',
        markersize=4,
        color='blue',
        #markeredgecolor='black',
        linewidth=0.5,
        zorder=10
    )

zoomax.plot(
    -135.3239, 57.0496,
    marker='X',
    markersize=4,
    color='black',
    #markeredgecolor='black',
    zorder=10
)

zoomax.text(
    -135.3238,57.0485,
    'Sitka Sound\nScience Center',
    fontsize=7,
    ha='center',
    va='top'
)

zoomax.text(
    -135.337,57.056,
    'Swan\nLake',
    fontsize=7,
    fontstyle='italic',
    color='blue',
    ha='center'
)

zoomax.text(
    -135.312,57.058,
    'Kaelke\nPond',
    fontsize=7,
    fontstyle='italic',
    color='blue',
    ha='center'
)

zoomax.text(
    -135.262,57.04,
    'Thimbleberry\nLake',
    fontsize=7,
    fontstyle='italic',
    color='blue',
    ha='center'
)

# zoomax.text(
#     -135.237,57.05,
#     'Heart\nLake',
#     fontstyle='italic',
#     color='blue',
#     ha='center',
#     fontsize=7
# )

zoomax.text(
    -135.235,57.049,
    'Heart\nLake',
    fontstyle='italic',
    color='blue',
    ha='left',
    va='top',
    fontsize=7
)

zoomax.text(
    -135.197,57.059,
    'Beaver\nLake',
    fontstyle='italic',
    color='blue',
    ha='left',
    fontsize=7
)

# ------------------------------------------------------------
# Remove axes
# ------------------------------------------------------------

zoomax.set_xticks([])
zoomax.set_yticks([])
zoomax.set_xlabel('')
zoomax.set_ylabel('')

# Black border around inset
for spine in zoomax.spines.values():
    spine.set_edgecolor('red')
    spine.set_linewidth(1)

    
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.08),ncol=3,fontsize=8.2,frameon=True)
fig.savefig(HERE/'sitka_zoom_ArcticDEM10m_latlon.png',dpi=600,bbox_inches='tight',pad_inches=.05)
fig.savefig(HERE/'sitka_zoom_ArcticDEM10m_latlon.pdf',bbox_inches='tight',pad_inches=.05)
# site.to_csv(HERE/'sitka_zoom_all_sample_types_site_means.csv',index=False)
# counts.to_csv(HERE/'sitka_zoom_all_sample_types_counts.csv',index=False)
#     #plt.show()
