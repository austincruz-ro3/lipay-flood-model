import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# downloads the data of Section 3.14: hourly rain at Sta. Cruz (NASA POWER, MERRA-2 corrected precipitation), ERA5 waves at two
# offshore points (Open-Meteo marine archive, model era5_ocean) and western North Pacific typhoon tracks (IBTrACS v04r01), 2007-2025
import urllib.request,time,os
OUT=ROOT+'/hazard'
os.makedirs(f'{OUT}/ibtracs',exist_ok=True)
def get(u,fn,timeout=600):
    if os.path.exists(fn): return
    for k in range(3):
        try: open(fn,'wb').write(urllib.request.urlopen(u,timeout=timeout).read()); print('ok',os.path.basename(fn),flush=True); return
        except Exception as e: print('retry',os.path.basename(fn),e,flush=True); time.sleep(10)
for y in range(2007,2026):
    get(f'https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=PRECTOTCORR&community=RE&longitude=119.91&latitude=15.77&start={y}0101&end={y}1231&format=JSON&time-standard=UTC',
        f'{OUT}/power_{y}.json',300)
for lat in ('16.0','15.5'):
    get(f'https://marine-api.open-meteo.com/v1/marine?latitude={lat}&longitude=119.5&start_date=2007-01-01&end_date=2025-12-31'
        '&hourly=wave_height,wave_period,wave_peak_period,wave_direction&models=era5_ocean&timezone=GMT',f'{OUT}/era5w_{lat}_119.5.json')
get('https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.WP.list.v04r01.csv',f'{OUT}/ibtracs/wp.csv',900)
get('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_coastline.geojson',f'{OUT}/ne_coast10.geojson')
