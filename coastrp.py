import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# COAST-RP storm-tide return levels (Dullaart et al., 2021) at the points nearest the campus and the Subic gauge.
# Needs COAST-RP.nc and COAST-RP_TC.nc from https://doi.org/10.4121/13392314 in the folder coastrp/
import netCDF4,numpy as np,json
RP=['0001','0002','0005','0010','0025','0050','0100','0250','0500','1000']; T=[1,2,5,10,25,50,100,250,500,1000]
out={}
for f,key in (('COAST-RP.nc','all'),('COAST-RP_TC.nc','tc')):
    d=netCDF4.Dataset(f'{ROOT}/coastrp/{f}'); x=d['station_x_coordinate'][:]; y=d['station_y_coordinate'][:]
    for name,(lat0,lon0) in {'stacruz':(15.765,119.905),'subic':(14.765,120.252)}.items():
        km=np.hypot((x-lon0)*111.32*np.cos(np.radians(lat0)),(y-lat0)*110.57); i=int(np.argmin(km))
        out[f'{key}_{name}']=dict(id=str(d['station_id'][i]),lat=float(y[i]),lon=float(x[i]),km=float(km[i]),T=T,
            rl=[None if np.ma.is_masked(d[f'storm_tide_rp_{r}'][i]) else float(d[f'storm_tide_rp_{r}'][i]) for r in RP])
json.dump(out,open(ROOT+'/out/coastrp.json','w'),indent=1); print({k:v['rl'][6] for k,v in out.items()})
