"""Plot species-specific COG–OMZ association bars and a combined scatter figure."""
import os, glob
from pathlib import Path
import numpy as np, pandas as pd
import xarray as xr
import scipy.ndimage as ndi
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

START, END = 1980, 2025
SCALE = 1.65

letter_color = "black"  # black or none
no_letters = str(letter_color).lower() in {"none", "transparent", "white"}
file_suffix = "_no_letters" if no_letters else ""

FONT_SUPTITLE = 16*SCALE
FONT_SUBTITLE = 12*SCALE
FONT_AXIS_LABEL = 11*SCALE
FONT_TICK = 9*SCALE
FONT_VALUE = 8*SCALE
FONT_STAT = 10*SCALE
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURE_DIR = PROJECT_ROOT / "figures" / "main" / "fig4"
TUNA = RAW_DATA_DIR / "biology" / "PublicPSTunaSetType.csv"
DEPTH = PROCESSED_DIR / "main" / "fig4"
AREA = PROCESSED_DIR / "main" / "fig4"
OUT = FIGURE_DIR
RESULTS_DIR = PROCESSED_DIR / "main" / "fig4"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SPECIES = {'BET': 'Bigeye (BET)', 'YFT': 'Yellowfin (YFT)', 'SKJ': 'Skipjack (SKJ)'}
PANEL_PREFIX = {'BET': 'b', 'YFT': 'd', 'SKJ': 'f'}

def significance_stars(p_value):
    """Convert a two-sided p value to the compact marker used on bars."""
    if p_value < 0.001:
        return '***'
    if p_value < 0.01:
        return '**'
    if p_value < 0.05:
        return '*'
    return ''

plt.rcParams['text.color'] = letter_color
plt.rcParams['axes.labelcolor'] = letter_color
plt.rcParams['axes.titlecolor'] = letter_color
# Tick marks remain visible; only their labels follow letter_color.
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'

def ens_nc(folder, filename):
    """Load an OMZ NetCDF cache and return its annual ensemble mean."""
    cache_path = folder / filename
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)

    with xr.open_dataset(cache_path) as ds:
        frame = ds.to_dataframe().reset_index()
        dimensions = list(ds.dims)

    if frame.empty:
        raise ValueError(f"OMZ cache is empty: {cache_path}")

    known_date_names = {"unnamed: 0", "date", "datetime", "time", "year"}
    date_column = next(
        (col for col in frame.columns if str(col).strip().lower() in known_date_names),
        None,
    )
    if date_column is None:
        raise ValueError(f"Could not identify a date/year column in {cache_path}")

    if str(date_column).strip().lower() == "year":
        years = pd.to_numeric(frame[date_column], errors="coerce")
    else:
        years = pd.to_datetime(frame[date_column], errors="coerce").dt.year

    if years.isna().any():
        raise ValueError(f"Invalid year/date values in {date_column!r}: {cache_path}")

    values = frame.drop(columns=[date_column, *dimensions], errors="ignore")
    values = values.select_dtypes(include=[np.number])
    if values.empty:
        raise ValueError(f"No numeric product data found in {cache_path}")

    ensemble = values.mean(axis=1, skipna=True)
    ensemble.index = years.astype(int)
    ensemble = ensemble.groupby(level=0).mean()
    return ensemble[(ensemble.index >= START) & (ensemble.index <= END)]


def metric(kind, th):
    """Load one OMZ depth or area metric for all years."""
    if kind == "Depth":
        folder = DEPTH
        filename = (
            f"OMZ{th}_Absolute_DepthAvgLogic_TS_{START}_{END}_"
            "lat-10_10_lon210_290_samelogic.nc"
        )
    else:
        folder = AREA
        filename = f"OMZ{th}_Area_Absolute_TS_{START}_{END}_lat-10_10_lon210_290.nc"
    return ens_nc(folder, filename)

def compute_cog():
    """Calculate smoothed annual CPUE-weighted longitude centroids."""
    d=pd.read_csv(TUNA); d=d[d.LatC1.between(-20,20)&d.Year.between(START,END)].copy(); d['Date']=pd.to_datetime(d[['Year','Month']].assign(DAY=1)); d['Lon']=np.mod(d.LonC1, 360.0); d['Lon']=np.round(d['Lon']).astype(int) % 360; out={}
    for sp in SPECIES:
        a=d.groupby(['Date','Lon'])[[sp,'NumSets']].sum().reset_index(); a=a[a.NumSets>0]; a['CPUE']=a[sp]/a.NumSets
        m=a.pivot(index='Date',columns='Lon',values='CPUE'); dates=pd.date_range(m.index.min(),m.index.max(),freq='MS'); lons=np.arange(a.Lon.min(),a.Lon.max()+1); m=m.reindex(index=dates,columns=lons).fillna(0)
        sm=pd.DataFrame(ndi.gaussian_filter(m.values,(18,2),mode='reflect'),index=dates,columns=lons); lo,hi=sm.min(1),sm.max(1); z=sm.subtract(lo,axis=0).divide((hi-lo).replace(0,1),axis=0); out[sp]=(z.mul(z.columns,axis=1).sum(1)/z.sum(1).replace(0,1)).groupby(lambda x:x.year).mean()
    return pd.DataFrame(out)
def main():
    """Create species bar charts and the supplementary scatter figure."""
    cog=compute_cog(); metrics={'OMZ20 Absolute Depth':metric('Depth',20),'OMZ60 Absolute Depth':metric('Depth',60),'OMZ20 Area':metric('Area',20),'OMZ60 Area':metric('Area',60)}; rows=[]
    display_labels={'OMZ20 Absolute Depth':'OMZ20\nAbsolute\nDepth','OMZ60 Absolute Depth':'OMZ60\nAbsolute\nDepth','OMZ20 Area':'OMZ20\nArea','OMZ60 Area':'OMZ60\nArea'}
    for name,ts in metrics.items():
        for sp in SPECIES:
            y=cog[sp].index.intersection(ts.index); r,p=pearsonr(cog.loc[y,sp],ts.loc[y]); rows.append((sp,name,r*r,p))
    res=pd.DataFrame(rows,columns=['Species','Metric','R2','p_value']); res.to_csv(RESULTS_DIR / 'COG_OMZ_metrics_R2_absolute_depth.csv',index=False)
    order=list(metrics); cols=['#8f9b72','#8f8299','#b8c09a','#b9adbf']

    # Export each species' bar chart separately.  A 5 x 4 inch canvas keeps
    # Use a consistent canvas for each species panel.
    for sp in SPECIES:
        fig_bar, a = plt.subplots(figsize=(9, 7))
        selected=res[res.Species==sp]
        v=[selected[selected.Metric==m].R2.iloc[0] for m in order]
        p_values=[selected[selected.Metric==m].p_value.iloc[0] for m in order]
        b=a.bar(range(4),v,color=cols,edgecolor='#555',linewidth=2.5)
        a.set_title(SPECIES[sp],fontweight='bold',fontsize=FONT_SUBTITLE)
        a.set_ylabel('$R^2$', fontsize=FONT_AXIS_LABEL)
        a.set_ylim(0,1)
        a.set_xticks(range(4))
        a.set_xticklabels([display_labels[m] for m in order],rotation=35,ha='right',fontsize=FONT_TICK)
        a.tick_params(axis='both',labelsize=FONT_TICK,color='black',labelcolor=letter_color,width=3,length=7)
        a.grid(False)  # no dashed gridlines behind the bars
        for q,w,p_value in zip(b,v,p_values):
            a.text(q.get_x()+q.get_width()/2,w+.02,f'{w:.2f}{significance_stars(p_value)}',ha='center',fontsize=FONT_VALUE)
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
        a.spines['left'].set_linewidth(3)
        a.spines['bottom'].set_linewidth(3)
        fig_bar.tight_layout()
        fig_bar.savefig(OUT / f'{PANEL_PREFIX[sp]}_COG_OMZ_metrics_R2_{sp}_bar_absolute_depth{file_suffix}.svg',dpi=600,bbox_inches='tight')
        plt.close(fig_bar)
        print(f"Saved bar chart at {OUT / f'{PANEL_PREFIX[sp]}_COG_OMZ_metrics_R2_{sp}_bar_absolute_depth{file_suffix}.svg'}")

if __name__=='__main__': main()