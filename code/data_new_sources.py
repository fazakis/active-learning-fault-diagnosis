"""Original-source acquisition for the fifteen corpora; no modelling or outcome-based selection.

Mendeley API layout was checked against the MIT-licensed BearingDatasets project,
commit 1ca6bf36937555e4b4e91619a21a4eefd5d0ad0c. Files remain in the private raw cache.
"""
from __future__ import annotations
import concurrent.futures as cf
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

PRIVATE = Path(os.environ.get('FAULT_DATA_CACHE',str(Path(__file__).resolve().parents[1]/'sources')))
RAW = PRIVATE / 'data_work/raw'
META = PRIVATE / 'data_work/manifests'
UA = 'Mozilla/5.0 (compatible; fault-diagnosis-data-preparation)'

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def get_json(url):
    for attempt in range(4):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':UA})
            with urllib.request.urlopen(req,timeout=90) as r:return json.load(r)
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)

def mendeley(did,version,include):
    api=f'https://data.mendeley.com/public-api/datasets/{did}'
    folders={f['id']:f for f in get_json(f'{api}/folders/{version}')}
    def prefix(fid):
        parts=[]
        while fid in folders:
            parts.append(folders[fid]['name']);fid=folders[fid].get('parent_id')
        return '/'.join(reversed(parts))
    def one(fid):
        p=prefix(fid)
        # Skip alternate representations/irrelevant branches before making API calls.
        if p and not any(fnmatch.fnmatch(p+'/',q.split('*')[0]+'*') or q.startswith(p+'/') for q in include):return []
        out=[]
        for f in get_json(f'{api}/files?folder_id={fid}&version={version}'):
            n=(p+'/' if p else '')+f['filename']
            if not any(fnmatch.fnmatch(n,q) for q in include):continue
            c=f['content_details']
            out.append({'name':n,'size':c['size'],'sha256':c['sha256_hash'],'url':c['download_url']})
        return out
    with cf.ThreadPoolExecutor(max_workers=4) as ex:out=[x for a in ex.map(one,['root',*folders]) for x in a]
    if not out:raise ValueError(f'No selected source files: {did}')
    return sorted(out,key=lambda x:x['name'])

SOURCES={
 'BRITO':('zx8pfhdtnb',3,['*.zip']),
 'MCC5':('p92gj2732w',2,['*.zip']),
 'UORED':('y2px5tg92h',5,['3_MatLab_Raw_Data_Files (.mat)/*/*.mat']),
 'KAIST':('ztmf3m7h5x',6,['vibration.zip']),
 'HUST':('cbv7jyx4p9',3,['HUST bearing dataset/*.mat']),
 'PMSM_STATOR':('rgn5brrgrn',2,['*.zip']),
 'DIESEL':('k22zxz29kr',1,['Features_2500RPM_60dB_full.mat']),
}

def inventory(name):
    META.mkdir(parents=True,exist_ok=True)
    cache=META/(name+'.json')
    if cache.exists():return json.loads(cache.read_text())
    if name in SOURCES:
        did,v,inc=SOURCES[name];files=mendeley(did,v,inc)
        source=f'https://data.mendeley.com/datasets/{did}/{v}'
    elif name=='HYDRAULIC':
        source='https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems'
        files=[{'name':'hydraulic.zip','url':'https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip'}]
    elif name=='PADERBORN':
        source='https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download'
        lock=Path(__file__).resolve().parent/'inventories/paderborn.json'
        files=[dict(x,url='https://groups.uni-paderborn.de/kat/BearingDataCenter/'+x['name']) for x in json.loads(lock.read_text())]
    elif name=='SEU':
        source='https://github.com/cathysiyu/Mechanical-datasets'
        lock=Path(__file__).resolve().parent/'inventories/seu.json'
        files=[dict(x,url='https://raw.githubusercontent.com/cathysiyu/Mechanical-datasets/master/gearbox/'+x['name']) for x in json.loads(lock.read_text()) if x['name'].startswith('gearset/')]
    elif name=='MIMII':
        source='https://zenodo.org/records/3384388'
        # Single fixed public SNR, pump machinery subset, all four machine IDs.
        r=get_json('https://zenodo.org/api/records/3384388')
        files=[{'name':f['key'],'size':f['size'],'url':f['links']['self'],'md5':f['checksum'].split(':')[-1]} for f in r['files'] if f['key']=='6_dB_pump.zip']
        if len(files)!=1:raise ValueError('MIMII fixed pump archive missing')
    else:raise ValueError(name)
    d={'dataset':name,'source':source,'files':files,'selected_before_model_evaluation':True}
    cache.write_text(json.dumps(d,indent=2));return d

def download(name,spec):
    rel=Path(spec['name'])
    if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe source path')
    path=RAW/name/rel;path.parent.mkdir(parents=True,exist_ok=True)
    expected=spec.get('sha256');size=spec.get('size')
    if path.exists() and (size is None or path.stat().st_size==size):
        actual=sha256(path)
        if expected is None or actual==expected:return dict(name=spec['name'],size=path.stat().st_size,sha256=actual,cached=True)
        # Preserve bad originals for investigation, never treat them as valid cache.
        path.rename(path.with_name(path.name+'.invalid-'+str(time.time_ns())))
    part=path.with_name(path.name+'.part')
    for attempt in range(8):
        have=part.stat().st_size if part.exists() else 0
        try:
            headers={'User-Agent':UA}
            if have:headers['Range']=f'bytes={have}-'
            req=urllib.request.Request(spec['url'],headers=headers)
            with urllib.request.urlopen(req,timeout=120) as r:
                resumed=have and r.status==206
                expected_transfer=int(r.headers.get('Content-Length','-1'))
                done=0
                with part.open('ab' if resumed else 'wb') as f:
                    while b:=r.read(1<<20):f.write(b);done+=len(b)
                if expected_transfer>=0 and done!=expected_transfer:raise IOError('Truncated response')
            if size is not None and part.stat().st_size!=size:raise IOError('Source size mismatch')
            actual=sha256(part)
            if expected is not None and actual!=expected:raise IOError('Source SHA256 mismatch')
            if spec.get('md5'):
                h=hashlib.md5()
                with part.open('rb') as f:
                    for b in iter(lambda:f.read(1<<20),b''):h.update(b)
                if h.hexdigest()!=spec['md5']:raise IOError('Source MD5 mismatch')
            os.replace(part,path)
            return dict(name=spec['name'],size=path.stat().st_size,sha256=actual,cached=False)
        except Exception as e:
            if attempt==7:raise
            print(json.dumps({'dataset':name,'file':spec['name'],'retry':attempt+1,'error':str(e)}),flush=True)
            time.sleep(min(2**attempt,30))

def run(names):
    manifests={}
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        fut={ex.submit(inventory,n):n for n in names}
        for f in cf.as_completed(fut):
            n=fut[f]
            try:
                manifests[n]=f.result();print(json.dumps({'dataset':n,'files':len(manifests[n]['files']),'status':'inventory_ready'}),flush=True)
            except Exception as e:print(json.dumps({'dataset':n,'status':'inventory_failed','error':str(e)}),flush=True)
    results={n:[] for n in manifests};errors={}
    # Interleave corpora, so small datasets become usable while large files download.
    jobs=[]
    for i in range(max(len(d['files']) for d in manifests.values())):
        for n,d in manifests.items():
            if i<len(d['files']):jobs.append((n,d['files'][i]))
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        fut={ex.submit(download,n,s):(n,s['name']) for n,s in jobs}
        for f in cf.as_completed(fut):
            n,filename=fut[f]
            try:
                results[n].append(f.result())
                print(json.dumps({'dataset':n,'complete':len(results[n]),'total':len(manifests[n]['files']),'file':filename}),flush=True)
                if len(results[n])==len(manifests[n]['files']):
                    (META/(n+'_verified.json')).write_text(json.dumps({'source':manifests[n]['source'],'files':results[n]},indent=2))
            except Exception as e:
                errors.setdefault(n,[]).append({'file':filename,'error':str(e)})
                print(json.dumps({'dataset':n,'file':filename,'status':'download_failed','error':str(e)}),flush=True)
    (META/'download_errors.json').write_text(json.dumps(errors,indent=2))
    if errors or len(manifests)!=len(names):raise RuntimeError('Some downloads failed; see private manifest')

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('names',nargs='*',default=['HYDRAULIC','BRITO','UORED','HUST','DIESEL','PADERBORN','KAIST','MCC5','PMSM_STATOR','MIMII','SEU'])
    run(ap.parse_args().names)
