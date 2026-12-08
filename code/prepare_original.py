"""Prepare the four established corpora; never fit a transform or read APS test.

The APS official test is extracted only by materialize_aps_test(), after a final
protocol lock has been written. Canonical corpora contain no split decisions.
"""
from pathlib import Path
import concurrent.futures, hashlib, io, json, re, time, zipfile, datetime
import numpy as np
import pandas as pd
from urllib.request import urlopen
from scipy.io import loadmat
from scipy.signal import resample_poly
from scipy.stats import skew, kurtosis

R = Path(__file__).resolve().parents[1]
C = R / 'data' / 'corpora'
RAW = R/'sources/original'
NEWRAW = R/'sources/original/cwru'
C.mkdir(parents=True, exist_ok=True)
NEWRAW.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(name, X, y, metadata, **extra):
    X, y = np.asarray(X, dtype='float32'), np.asarray(y, dtype=int)
    assert len(X) == len(y) and not np.isinf(X).any()
    assert np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.savez_compressed(C / (name+'.npz'), X=X, y=y, **extra)
    metadata.update(dataset=name, rows=len(y), n_features=X.shape[1],
                    n_classes=len(np.unique(y)), class_counts=np.bincount(y).tolist(),
                    canonical_sha256=sha(C/(name+'.npz')))
    (C / (name+'.json')).write_text(json.dumps(metadata, indent=2)+'\n')
    print(name, len(y), X.shape[1], flush=True)

def signal_features(w, fs=12000):
    w = np.asarray(w, dtype=float)
    a = np.abs(w)
    rms = np.sqrt(np.mean(w*w, axis=1))
    p = np.abs(np.fft.rfft(w-w.mean(axis=1, keepdims=True)))**2
    p[:, 0] = 0
    total = p.sum(1)+1e-30
    fr = np.linspace(0, fs/2, p.shape[1])
    pn = p/total[:, None]
    f = [w.mean(1), w.std(1), rms, a.mean(1), a.max(1), np.ptp(w,axis=1),
         skew(w,axis=1), kurtosis(w,axis=1), a.max(1)/(rms+1e-12),
         np.mean(np.signbit(w[:,1:]) != np.signbit(w[:,:-1]),axis=1),
         (pn*fr).sum(1), np.sqrt((pn*fr**2).sum(1)),
         -(pn*np.log(pn+1e-30)).sum(1), fr[p.argmax(1)]]
    for band in np.array_split(np.arange(1,p.shape[1]),8):
        f.append(p[:,band].sum(1)/total)
    return np.nan_to_num(np.column_stack(f),nan=0)

FEATURES = ['mean','std','rms','mean_abs','peak_abs','peak_to_peak','skew',
            'excess_kurtosis','crest_factor','zero_crossing_rate',
            'spectral_centroid','spectral_rms_frequency','spectral_entropy',
            'peak_frequency']+[f'spectral_band_{i}' for i in range(8)]

def originals():
    p=R/'sources/original/converted_dataset.csv'
    df=pd.read_csv(p)
    features = [
        'Ia', 'Ib', 'VDC', 'IDC',
        'T1', 'T2', 'T3', 'VD',
        'Ia_original', 'Ia_arduino', 'Ib_original', 'Ib_arduino',
        'IDC_original', 'IDC_arduino', 'Power_DC', 'Power_AC',
        'Current_Imbalance', 'Temp_Diff_Max', 'Ia_Normalized', 'Ib_Normalized',
        'VDC_RateOfChange', 'IDC_RateOfChange', 'VDC_MovingAvg', 'IDC_MovingAvg',
    ]
    n=len(df)
    keep=df.FDD.notna() & ~np.isinf(df[features].to_numpy(float)).any(axis=1)
    condition_position=df.groupby('FDD',sort=False).cumcount()
    keep &= condition_position>=9
    sequence=df.index.to_numpy()[keep]
    df=df.loc[keep]
    labels=sorted(df.FDD.unique())
    y=pd.Categorical(df.FDD,categories=labels).codes.astype(int)
    save('PMSM',df[features],y,dict(features=features,label_mapping=labels,
         source='https://zenodo.org/records/14482932',source_repository='https://github.com/bachaabdelkabir/PMSM-inverter-fault-diagnosis',input_representation='Converted motor measurements; source hash and feature list retained.',raw_sha256=sha(p),rows_raw=n,
         rows_removed=n-len(df),synthetic=False,
         group_caveat='Physical run identifiers have not been established. Row holdouts assess this corpus, not unseen machines or runs.',
         excluded=[c for c in df if c not in features and c != 'FDD'] + ['FDD as predictor','first 9 rows of each condition source'],group_split='purged_within_recording_blocks',
         preprocessing_guard='First nine rows of each condition removed because converted diff/rolling10 otherwise cross source-file boundaries. Nine-row purge around validation blocks.',
         sampling_scope='One source file per condition; blocked within-recording evaluation only.'),source_sequence=sequence)
    p=RAW/'ai4i.zip'
    with zipfile.ZipFile(p) as z:df=pd.read_csv(z.open('ai4i2020.csv'))
    num=['Air temperature [K]','Process temperature [K]',
         'Rotational speed [rpm]','Torque [Nm]','Tool wear [min]']
    types=['L','M','H']
    X=np.column_stack([df[num].to_numpy(float)]+[(df.Type==t).to_numpy(float) for t in types])
    save('AI4I',X,df['Machine failure'],dict(features=num+['Type='+t for t in types],
         label_mapping=['normal','failure'],synthetic=True,
         source='https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset',
         raw_sha256=sha(p),license='CC BY 4.0',group_split='stratified_rows',
         excluded=['UDI','Product ID','TWF','HDF','PWF','OSF','RNF']))
    p=RAW/'aps.zip'
    with zipfile.ZipFile(p) as z:
        name=next(n for n in z.namelist() if n.endswith('aps_failure_training_set.csv'))
        b=z.read(name)
    lines=b.decode().splitlines()
    skip=next(i for i,l in enumerate(lines) if l.startswith('class,'))
    df=pd.read_csv(io.BytesIO(b),skiprows=skip,na_values='na')
    assert len(df)==60000
    save('APS',df.iloc[:,1:],(df['class']=='pos').to_numpy(int),dict(
         features=df.columns[1:].tolist(),label_mapping=['non-APS','APS failure'],
         source='https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks',
         raw_sha256=sha(p),training_member=name,training_member_sha256=hashlib.sha256(b).hexdigest(),
         synthetic=False,license='CC BY 4.0',group_split='official_test',
         official_test='Not read by this preparation. Materialize only after final protocol lock.',
         test_caveat='One shared official test population; training pool draws and AL seeds are not independent test sets.'))

def cwru():
    """Add both other OR positions at .007/.021, preserving ten fault classes."""
    sources=json.loads((RAW/'cwru/sources.json').read_text())
    url='https://engineering.case.edu/bearingdatacenter'
    X=[];ys=[];gs=[];ls=[];positions=[]
    for s in sources:
        p=RAW/'cwru'/s['file']
        if not p.exists():p=NEWRAW/s['file']
        d=loadmat(p)
        keys=[k for k in d if k.endswith('DE_time')]
        expected='X'+p.stem.zfill(3)+'_DE_time'
        if expected in keys:keys=[expected]
        assert len(keys)==1
        a=d[keys[0]].ravel()
        if s['class']==0:a=resample_poly(a,1,4)
        n=len(a)//1024
        w=a[:n*1024].reshape(n,1024)
        X.extend(signal_features(w));ys.extend([s['class']]*n)
        gs.extend([s['file']]*n);ls.extend([s['load']]*n)
        positions.extend([s.get('position',6 if s['class'] in [3,6,9] else -1)]*n)
        s.update(sha256=sha(p),windows=n,channel=keys[0])
    save('CWRU',X,ys,dict(features=FEATURES,label_mapping=['normal','IR007','B007','OR007','IR014','B014','OR014','IR021','B021','OR021'],
         source=url,sources=sources,synthetic=False,group_split='class_recording',
         window_samples=1024,overlap=0,sampling_hz=12000,n_recordings=len(sources),
         expansion='16 extra OR recordings at 3/12 oclock; OR position is not a separate class. All complete nonoverlapping windows retained before pool sampling.',
         group_unit='whole source recording',group_caveat='Whole recordings stay together. Specimen identities across loads are not established; no unseen-bearing claim. Main has repeated recording holdouts; transfer holds out each of four loads.'),
         groups=np.asarray(gs),loads=np.asarray(ls),positions=np.asarray(positions))

def materialize_aps_test():
    assert (R/'protocol.json').exists()
    p=RAW/'aps.zip'
    with zipfile.ZipFile(p) as z:
        name=next(n for n in z.namelist() if n.endswith('aps_failure_test_set.csv'))
        b=z.read(name)
    skip=next(i for i,l in enumerate(b.decode().splitlines()) if l.startswith('class,'))
    df=pd.read_csv(io.BytesIO(b),skiprows=skip,na_values='na')
    assert len(df)==16000
    assert df.columns[1:].tolist()==json.loads((C/'APS.json').read_text())['features']
    assert set(df['class'])=={'neg','pos'}
    np.savez_compressed(C/'APS_official_test.npz',X=df.iloc[:,1:].to_numpy('float32'),
                        y=(df['class']=='pos').to_numpy(int))
    (C/'aps_test_materialization.json').write_text(json.dumps(dict(
         source_member=name,sha256=hashlib.sha256(b).hexdigest(),rows=16000,
         materialized_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),canonical_sha256=sha(C/'APS_official_test.npz'),
         protocol_lock_sha256=sha(R/'protocol.json')),indent=2))

if __name__=='__main__':
    import sys
    if '--aps-test' in sys.argv:materialize_aps_test()
    else:originals();cwru()
