import pandas as pd, numpy as np, matplotlib.pyplot as plt, calendar
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Inputs
df=pd.read_csv("SEAK_WaterIsotopeDataset_20260929.csv",low_memory=False)
clim=pd.read_csv("Sitka_Airport_1991_2020_monthly_climate_normals_revised.csv")
for c in ["d18O","d2H","Longitude","Precipitation (mm)"]: df[c]=pd.to_numeric(df[c],errors="coerce")
raw=df.Collection_Date.astype(str).str.extract(r"^(\d{1,2}/\d{1,2}/\d{2,4})")[0]
df["date"]=pd.to_datetime(raw,errors="coerce"); df["DOY"]=df.date.dt.dayofyear; df["month"]=df.date.dt.month; df["dxs"]=df.d2H-8*df.d18O
prec=df[df.Longitude.ge(-141)&df.Type.eq("Precipitation")&df.d18O.notna()&df.d2H.notna()&df.DOY.notna()].copy()
prec["Location_group"]=np.select([prec.Site_Name.eq("SitkaSoundScienceCenter"),prec.Site_Name.eq("MontanaCreekPrecipitation")],["Sitka","Juneau"],default="Outer coast")
colors={"Sitka":"#2166ac","Juneau":"#d95f02","Outer coast":"#1b9e77"}; markers={"Sitka":"s","Juneau":"P","Outer coast":"o"}
sw=prec[prec.Location_group.eq("Sitka")&prec["Precipitation (mm)"].gt(0)]
def wstats(g,col):
 x=g[col].to_numpy(float); w=g["Precipitation (mm)"].to_numpy(float); mu=np.average(x,weights=w); den=w.sum()-(w*w).sum()/w.sum(); sd=np.sqrt((w*(x-mu)**2).sum()/den); return mu,sd/np.sqrt(len(x))
rows=[]
for m,g in sw.groupby("month"):
 o,ose=wstats(g,"d18O"); d,dse=wstats(g,"dxs"); rows.append([m,o,ose,d,dse])
mi=pd.DataFrame(rows,columns=["month","d18O_w","d18O_wSE","dxs_w","dxs_wSE"]).sort_values("month")
mid=np.array([16,45,75,105,136,166,197,228,258,289,319,350]); mi["DOY_plot"]=mi.month.map(dict(enumerate(mid,1))); months=[calendar.month_abbr[i] for i in range(1,13)]
fig,axs=plt.subplots(4,1,figsize=(9,12),sharex=True,gridspec_kw={"hspace":0.04}); fig.subplots_adjust(left=.12,right=.88,bottom=.08,top=.97)
for i,ax in enumerate(axs):
 ax.spines["top"].set_visible(False); ax.spines["bottom"].set_visible(False)
 if i%2==0: ax.spines["right"].set_visible(False); ax.yaxis.set_label_position("left"); ax.yaxis.tick_left()
 else: ax.spines["left"].set_visible(False); ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
axs[-1].spines["bottom"].set_visible(True)
panel_labels = ["A.", "B.", "C.", "D."]
for ax, lab in zip(axs, panel_labels):
    ax.text(
        0.01, 0.97, lab,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold"
    )
for ax,ycol,ylabel,wcol,ecol in [(axs[0],"d18O",r"$\delta^{18}$O (‰ VSMOW)","d18O_w","d18O_wSE"),(axs[1],"dxs","Deuterium excess (‰)","dxs_w","dxs_wSE")]:
 for grp in ["Sitka","Juneau","Outer coast"]:
  q=prec[prec.Location_group.eq(grp)]; ax.scatter(q.DOY,q[ycol],c=colors[grp],s=30,marker=markers[grp],alpha=.78,edgecolors="k",linewidths=.35,zorder=3)
 ax.plot(mi.DOY_plot,mi[wcol],color="black",lw=1.5,zorder=5); ax.errorbar(mi.DOY_plot,mi[wcol],yerr=mi[ecol],fmt="s",ms=7.5,mfc="white",mec="black",mew=1.3,ecolor="black",elinewidth=1,capsize=3,zorder=6); ax.set_ylabel(ylabel); ax.grid(alpha=.12)
axs[2].errorbar(mid,clim.temp_mean_C,yerr=clim.temp_sd_C,fmt="s",ms=7,mfc="white",mec="black",mew=1.3,ecolor="black",elinewidth=1,capsize=3); axs[2].plot(mid,clim.temp_mean_C,"k-",lw=1.2); axs[2].set_ylabel("Air temperature (°C)\n1991–2020 mean ± 1 SD"); axs[2].grid(alpha=.12)
lo=np.maximum(clim.precip_mean_mm-clim.precip_q25_mm,0); hi=np.maximum(clim.precip_q75_mm-clim.precip_mean_mm,0)
axs[3].plot(mid,clim.precip_mean_mm,color="black",lw=1.2,zorder=3)
axs[3].errorbar(mid,clim.precip_mean_mm,yerr=np.vstack([lo,hi]),fmt="o",ms=5.5,mfc="black",mec="black",ecolor="black",elinewidth=1,capsize=3,zorder=4); axs[3].set_ylabel("Monthly precipitation (mm)\n1991–2020 mean; bars = Q25–Q75"); axs[3].grid(alpha=.12)
axs[3].set_xticks(mid); axs[3].set_xticklabels(months); axs[3].set_xlabel("Month")
for ax in axs[:-1]: ax.tick_params(axis="x",bottom=False,labelbottom=False)
handles=[Line2D([0],[0],marker=markers[g],color="none",mfc=colors[g],mec="k",markersize=6.5,label=g) for g in ["Sitka","Juneau","Outer coast"]]+[Line2D([0],[0],marker="s",color="black",mfc="white",mec="black",lw=1.5,markersize=7,label="Sitka monthly amount-weighted isotope mean ± SE")]
fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.875,.735),
           fontsize=8.2, frameon=True, ncol=2)

# Outer rectangle aligned exactly with the four-panel axes boundaries.
fig.canvas.draw()
positions = [ax.get_position() for ax in axs]
x0 = min(pos.x0 for pos in positions)
x1 = max(pos.x1 for pos in positions)
y0 = min(pos.y0 for pos in positions)
y1 = max(pos.y1 for pos in positions)
fig.add_artist(Rectangle((x0, y0), x1-x0, y1-y0,
                         transform=fig.transFigure, fill=False,
                         edgecolor="black", linewidth=1.0,
                         zorder=20, clip_on=False))

fig.savefig("precipitation_isotopes_monthly_climate_Sitka_1991_2020_final.png",dpi=600,bbox_inches="tight")
fig.savefig("precipitation_isotopes_monthly_climate_Sitka_1991_2020_final.pdf",bbox_inches="tight")
#plt.show()
