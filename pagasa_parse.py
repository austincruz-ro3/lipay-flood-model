import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Storm surge warnings of PAGASA (2021-2026) that list Santa Cruz, Zambales: storm, time and forecast surge band
import pdfplumber,re,json,os,sys
D=sys.argv[1] if len(sys.argv)>1 else ROOT+'/pagasa_pdf'
if not os.path.isdir(D) or not os.listdir(D):                       # download the public archive once
    import urllib.request
    URL='https://pubfiles.pagasa.dost.gov.ph/pagasaweb/files/tamss/weather/stormsurge/'
    os.makedirs(D,exist_ok=True); idx=urllib.request.urlopen(URL).read().decode()
    for f in re.findall(r'<a href="([^"]+\.pdf)">',idx): urllib.request.urlretrieve(URL+f,f'{D}/{f}')
rows=[]
for fn in sorted(os.listdir(D)):
    if not fn.lower().endswith('.pdf'): continue
    try:
        band=None; prov=None; hit=[]
        with pdfplumber.open(f'{D}/{fn}') as pdf:
            for page in pdf.pages:
                for t in page.extract_tables():
                    for row in t:
                        if len(row)<3: continue
                        c=[(x or '').replace('\n',' ').strip() for x in row]
                        if c[0].startswith('Estimated'): continue
                        if re.search(r'\d',c[0]) or 'meter' in c[0].lower(): band=re.sub(r'\s+',' ',c[0])
                        if c[1]: prov=c[1]
                        if prov and 'ZAMBALES' in prov.upper() and re.search(r'SANTA\s+CRUZ|STA\.?\s*CRUZ',c[2].upper()):
                            hit.append(band)
        if hit: rows.append(dict(file=fn,band=hit[0]))
    except Exception as e:
        print('fail',fn,e,file=sys.stderr)
for r in rows:
    m=re.search(r'_([A-Z]+)_(\d{8,10})',r['file']) or re.search(r'([A-Z]+)_(\d{8})',r['file'])
    r['storm']=m.group(1) if m else r['file']; r['time']=m.group(2) if m else ''
json.dump(rows,open(ROOT+'/out/pagasa_stacruz.json','w'),indent=1)
from collections import OrderedDict
S=OrderedDict()
for r in rows: S.setdefault((r['storm'],r['time'][:4]),[]).append(r['band'])
for k,v in S.items(): print(k,len(v),sorted(set(v)))
