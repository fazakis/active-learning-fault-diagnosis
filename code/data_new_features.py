"""Fixed, label-independent signal features for the 11-corpus expansion.

The original raw recordings stay private. No fitted transform, outcome-driven
feature selection, overlapping windows, or inferred physical identities are used.
Dataset-specific target and grouping choices are saved with the canonical arrays.
"""
from __future__ import annotations
import argparse
import io
import json
import os
from pathlib import Path
import re
import sys
import zipfile

HERE = Path(__file__).resolve().parent
PRIVATE = Path(os.environ.get('FAULT_DATA_CACHE', str(Path(__file__).resolve().parents[1]/'sources')))

import numpy as np
import pandas as pd
from scipy.io import loadmat, wavfile
from scipy.fft import rfft
from data_new_sources import sha256

RAW = PRIVATE/'data_work/raw'
META = PRIVATE/'data_work/manifests'
OUT = Path(os.environ.get('FAULT_CORPUS_OUT', str(HERE.parent/'data/corpora')))
FN = ['mean','std','rms','mean_abs','max_abs','peak_to_peak','skewness','kurtosis',
      'crest_factor','shape_factor','impulse_factor','clearance_factor','median','iqr',
      'zero_crossing_rate','spectral_centroid_nyquist','spectral_spread_nyquist',
      'spectral_entropy','peak_frequency_nyquist','power_0_10pct','power_10_40pct','power_40_100pct']

def features(w):
    """Rows are non-overlapping windows, not independent sampling units."""
    x=np.asarray(w,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]<8 or not np.isfinite(x).all():
        raise ValueError('Invalid raw signal window')
    eps=1e-30
    mean=x.mean(1); d=x-mean[:,None]; std=np.sqrt(np.mean(d*d,axis=1))
    rms=np.sqrt(np.mean(x*x,axis=1)); ma=np.mean(np.abs(x),axis=1); peak=np.max(np.abs(x),axis=1)
    standardized=d/np.maximum(std[:,None],eps)
    skew=np.mean(standardized**3,axis=1); kurt=np.mean(standardized**4,axis=1)
    q=np.quantile(x,[.25,.5,.75],axis=1)
    p=np.abs(rfft(d,axis=1))**2
    freq=np.linspace(0,1,p.shape[1]); total=p.sum(1)
    prob=p/np.maximum(total[:,None],eps)
    centroid=prob@freq
    spread=np.sqrt(np.maximum(prob@(freq*freq)-centroid*centroid,0))
    entropy=-np.sum(prob*np.log(np.maximum(prob,eps)),axis=1)/np.log(p.shape[1])
    a=[mean,std,rms,ma,peak,np.ptp(x,axis=1),skew,kurt,
       peak/np.maximum(rms,eps),rms/np.maximum(ma,eps),peak/np.maximum(ma,eps),
       peak/np.maximum(np.mean(np.sqrt(np.abs(x)),axis=1)**2,eps),q[1],q[2]-q[0],
       np.mean(np.signbit(x[:,1:])!=np.signbit(x[:,:-1]),axis=1),centroid,spread,entropy,
       freq[np.argmax(p,axis=1)],prob[:,freq<.1].sum(1),prob[:,(freq>=.1)&(freq<.4)].sum(1),prob[:,freq>=.4].sum(1)]
    out=np.column_stack(a).astype(np.float32)
    if not np.isfinite(out).all():raise ValueError('Nonfinite extracted feature')
    return out

def window_features(signal, samples):
    x=np.asarray(signal)
    if x.ndim==1:x=x[:,None]
    n=len(x)//samples
    if n<1:raise ValueError('Recording shorter than one fixed window')
    result=[]
    for start in range(0,n,16):
        stop=min(n,start+16)
        result.append(np.concatenate([features(x[start*samples:stop*samples,c].reshape(stop-start,samples)) for c in range(x.shape[1])],axis=1))
    return np.concatenate(result),len(x)-n*samples

def verified(name):
    m=json.loads((META/(name+'_verified.json')).read_text())
    for f in m['files']:
        path=RAW/name/f['name']
        if path.stat().st_size!=f['size'] or sha256(path)!=f['sha256']:
            raise ValueError('Raw checksum mismatch: '+f['name'])
    return m

class Corpus:
    def __init__(self,name,labels,channels,metadata):
        self.name=name; self.labels=labels; self.channels=channels; self.meta=metadata
        self.X=[];self.y=[];self.groups=[];self.loads=[];self.recordings=[];self.positions=[]
        self.audit=[];self.skipped=[]
    def add(self,signal,window,label,group,recording,load='unspecified'):
        x=np.asarray(signal)
        if x.ndim==1:x=x[:,None]
        assert x.shape[1]==len(self.channels),(recording,x.shape,self.channels)
        f,remainder=window_features(x,window); n=len(f)
        self.X.append(f);self.y.extend([self.labels.index(label)]*n);self.groups.extend([str(group)]*n)
        self.loads.extend([str(load)]*n);self.recordings.extend([str(recording)]*n);self.positions.extend(range(n))
        self.audit.append(dict(recording=recording,group=str(group),label=label,condition=str(load),samples=len(x),window_samples=window,rows=n,discarded_tail_samples=remainder))
        if len(self.audit)%100==0:print(json.dumps({'dataset':self.name,'recordings':len(self.audit),'rows':len(self.y)}),flush=True)
    def save(self,source):
        X=np.concatenate(self.X).astype('float32'); y=np.asarray(self.y,dtype=np.int64)
        groups=np.asarray(self.groups);recordings=np.asarray(self.recordings)
        assert len(np.unique(y))==len(self.labels) and len(X)==len(y)
        assert np.isfinite(X).all() and len(set(self.labels))==len(self.labels)
        rowids=np.char.add(np.char.add(recordings,':window:'),np.asarray(self.positions).astype(str))
        assert len(np.unique(rowids))==len(rowids),'Duplicate source window'
        OUT.mkdir(parents=True,exist_ok=True)
        path=OUT/(self.name+'.npz');temp=path.with_suffix('.tmp.npz')
        np.savez_compressed(temp,X=X,y=y,groups=groups,loads=np.asarray(self.loads),recordings=recordings,positions=np.asarray(self.positions))
        os.replace(temp,path)
        md=dict(dataset=self.name,rows=len(y),n_classes=len(self.labels),n_features=X.shape[1],features=[c+'_'+f for c in self.channels for f in FN],
                label_mapping=self.labels,healthy_class=0,synthetic=False,source=source['source'],
                raw_files=source['files'],feature_protocol='22 fixed time/frequency statistics per channel; nonoverlapping windows; frequencies normalized to Nyquist; no learned feature transform.',
                class_counts=np.bincount(y).tolist(),groups=len(np.unique(groups)),recordings=len(np.unique(recordings)),
                class_group_counts={lab:len(np.unique(groups[y==i])) for i,lab in enumerate(self.labels)},
                preprocessing='None fitted here. Imputation and scaling are restricted to labelled training data by the experiment worker.',
                corpus_sha256=sha256(path),recording_manifest=self.audit,excluded_recordings=self.skipped,**self.meta)
        (OUT/(self.name+'.json')).write_text(json.dumps(md,indent=2))
        print(json.dumps({'dataset':self.name,'status':'ready','rows':len(y),'features':X.shape[1],'class_counts':md['class_counts'],'groups':md['groups']}),flush=True)

def hust():
    name='HUST';src=verified(name)
    labels=['normal','inner','outer','ball','inner+ball','inner+outer','outer+ball']
    codes=dict(zip(['N','I','O','B','IB','IO','OB'],labels))
    c=Corpus(name,labels,['acceleration'],dict(license='CC BY 4.0',group_split='group_holdout',group_unit='fault-code and bearing-type specimen proxy',group_caveat='Same fault/type across loads is kept together conservatively. Separate physical specimen IDs are not supplied; these are specimen proxies, not certified independent bearings.',sampling_rate_hz=51200,window_seconds=.5))
    for f in sorted((RAW/name).rglob('*.mat')):
        m=re.fullmatch(r'(N|IB|IO|OB|I|O|B)([4-8])0([024])',f.stem)
        if not m:raise ValueError(f.name)
        x=loadmat(f,squeeze_me=True)['data'].ravel()
        c.add(x,25600,codes[m[1]],m[1]+m[2],f.stem,load=int(m[3])*100)
    c.save(src)

def uored():
    name='UORED';src=verified(name)
    c=Corpus(name,['healthy','developing','faulty'],['acceleration'],dict(license='CC BY 4.0',group_split='group_holdout',group_unit='physical bearing',group_caveat='All stages and records of a physical bearing stay together. Documented fault-type/load confounding remains; target is stage rather than fault type. Speed, load and temperature channels are excluded.',sampling_rate_hz=42000,window_seconds=.5))
    for f in sorted((RAW/name).rglob('*.mat')):
        m=re.fullmatch(r'([HIOBC])_(\d+)_(\d)',f.stem)
        if not m:raise ValueError(f.name)
        mat=loadmat(f);x=mat[f.stem];assert x.shape[1]==5
        c.add(x[:,0],21000,c.labels[int(m[3])],'bearing_'+m[2],f.stem)
    c.save(src)

def brito():
    name='BRITO';src=verified(name)
    c=Corpus(name,['normal','unbalance','misalignment','looseness'],['accel_coupling_vertical','accel_coupling_horizontal','accel_disc_vertical','accel_disc_horizontal'],dict(license='CC BY 4.0',group_split='group_holdout',group_unit='separately reset experimental test',group_caveat='Twenty tests, five per class. Each test is held intact; 420 adjacent files within a test are not independent runs.',sampling_rate_hz=25000,window_seconds=1))
    for archive in sorted((RAW/name).glob('*.zip')):
        m=re.match(r'Test (\d+)_(.+)',archive.stem);assert m
        label=next(lab for lab in c.labels if lab in m[2].lower())
        with zipfile.ZipFile(archive) as z:
            for member in sorted(z.namelist()):
                if not member.endswith('.npy'):continue
                x=np.load(io.BytesIO(z.read(member)),allow_pickle=False);assert x.shape==(4,25000)
                c.add(x.T,25000,label,'test_'+m[1],member)
    c.save(src)

def paderborn():
    import libarchive
    name='PADERBORN';src=verified(name)
    c=Corpus(name,['normal','inner','outer','inner+outer'],['vibration'],dict(license='CC BY-NC 4.0',group_split='group_holdout',group_unit='physical bearing',group_caveat='All four operating conditions and repeats of each of 32 bearings are kept together. Artificial and accelerated-life damage are both retained.',sampling_rate_hz=64000,window_seconds=1,source_reader_acknowledgement='Nested MAT layout cross-checked against MIT BearingDatasets, commit 1ca6bf36937555e4b4e91619a21a4eefd5d0ad0c.'))
    for archive in sorted((RAW/name).glob('*.rar')):
        bearing=archive.stem
        label='normal' if re.fullmatch(r'K00[1-6]',bearing) else {'KA':'outer','KI':'inner','KB':'inner+outer'}[bearing[:2]]
        with libarchive.file_reader(str(archive)) as ar:
            for member in ar:
                if not member.pathname.endswith('.mat'):continue
                stem=Path(member.pathname).stem
                if stem=='N15_M01_F10_KA08_2':
                    c.skipped.append(dict(recording=stem,reason='Known original zero-padded truncated MAT file; no imputation or signal reconstruction.'));continue
                data=b''.join(member.get_blocks());mat=loadmat(io.BytesIO(data),squeeze_me=True,struct_as_record=False)[stem]
                channels={v.Name:v.Data for v in mat.Y}
                condition=stem.split('_'+bearing)[0]
                c.add(np.asarray(channels['vibration_1']).ravel(),64000,label,bearing,stem,condition)
    c.save(src)

def pmsm_stator():
    from nptdms import TdmsFile
    name='PMSM_STATOR';src=verified(name)
    c=Corpus(name,['healthy','coil_short','interturn_short'],['vibration_z'],dict(license='CC BY 4.0',group_split='leave_condition_out',condition_field='loads',group_unit='motor capacity',group_caveat='Three motor capacities define three held-out-capacity conditions, not five independent splits. All severities/current-vibration counterparts from a capacity are kept together. Vibration only is used.',sampling_rate_hz=25600,window_seconds=1))
    for archive in sorted((RAW/name).glob('*.zip')):
        with zipfile.ZipFile(archive) as z:
            for member in sorted(z.namelist()):
                if '_vibration_' not in member or not member.endswith('.tdms'):continue
                stem=Path(member).stem
                m=re.fullmatch(r'(\d+)W_(.+)_vibration_(coil|interturn)',stem);assert m,stem
                severity=float(m[2].replace('_','.'))
                label='healthy' if severity==0 else m[3]+'_short'
                td=TdmsFile.read(io.BytesIO(z.read(member)))
                channels=[ch for g in td.groups() for ch in g.channels() if len(ch)>0]
                # Original vibration TDMS has a single measured channel.
                assert len(channels)==1,(stem,[(ch.name,len(ch)) for ch in channels])
                x=channels[0][:]
                c.add(x,25600,label,'motor_'+m[1]+'W',stem,m[1])
    c.save(src)

def kaist():
    name='KAIST';src=verified(name)
    c=Corpus(name,['normal','inner','outer','misalignment','unbalance'],['motor_x','motor_y','motor_z','bearing_vertical'],dict(license='CC BY 4.0',group_split='leave_condition_out',condition_field='loads',group_unit='whole load condition',group_caveat='Three leave-load-out conditions; records stay intact. Does not demonstrate unseen physical specimen generalization. Only the complete vibration modality is used; incomplete audio/current channels are excluded.',sampling_rate_hz=25600,window_seconds=1))
    with zipfile.ZipFile(RAW/name/'vibration.zip') as z:
        for member in sorted(z.namelist()):
            if not member.endswith('.mat') or '__MACOSX' in member or Path(member).name.startswith('._'):continue
            stem=Path(member).stem
            m=re.match(r'(\d+)Nm_(.+)',stem);assert m,stem
            state=m[2].lower()
            label='normal' if state=='normal' else 'inner' if state.startswith('bpfi') else 'outer' if state.startswith('bpfo') else 'misalignment' if state.startswith('misalign') else 'unbalance' if state.startswith('unbal') else None
            assert label,stem
            mat=loadmat(io.BytesIO(z.read(member)))
            x=mat['Signal'][0,0]['y_values']['values'][0,0]
            c.add(x,25600,label,'load_'+m[1]+'Nm',stem,m[1])
    c.save(src)

def mcc5():
    name='MCC5';src=verified(name)
    labels=['healthy','missing_tooth','gear_pitting','gear_wear','tooth_crack','tooth_break','tooth_break+inner','tooth_break+outer']
    mapping=dict(zip(['health','miss_teeth','gear_pitting','gear_wear','teeth_crack','teeth_break','teeth_break_and_bearing_inner','teeth_break_and_bearing_outer'],labels))
    columns=['motor_vibration_x','motor_vibration_y','motor_vibration_z','gearbox_vibration_x','gearbox_vibration_y','gearbox_vibration_z']
    c=Corpus(name,labels,['motor_x','motor_y','motor_z','gearbox_x','gearbox_y','gearbox_z'],dict(license='CC BY 4.0',group_split='group_holdout',group_unit='whole operating-condition recording',group_caveat='Each entire nominal60-second recording stays together. Severity grades are collapsed into broad fault types before modelling. Physical specimen IDs are not established; no unseen-specimen claim.',sampling_rate_hz=12800,window_seconds=1,raw_column_selection='Six explicitly named vibration channels only. Speed, torque and unnamed extra CSV columns are not predictors. Actual stored record lengths determine complete windows.'))
    for archive in sorted((RAW/name).glob('*.zip')):
        with zipfile.ZipFile(archive) as z:
            for member in sorted(z.namelist()):
                if not member.lower().endswith('.csv') or '__MACOSX' in member or Path(member).name.startswith('._'):continue
                stem=Path(member).stem
                state=next((s for s in sorted(mapping,key=len,reverse=True) if stem.startswith(s+'_')),None)
                assert state,stem
                with z.open(member) as f:df=pd.read_csv(f,usecols=columns)
                assert set(df.columns)==set(columns),(stem,df.columns.tolist())
                c.add(df[columns].to_numpy(),12800,mapping[state],stem,stem)
    c.save(src)

def seu():
    name='SEU';src=verified(name)
    c=Corpus(name,['healthy','chipped','missing_tooth','root_crack','surface_wear'],['planetary_x','planetary_y','planetary_z'],dict(license='No explicit data license located in the original repository; raw data not republished.',group_split='leave_condition_out',condition_field='loads',group_unit='whole operating condition',group_caveat='Two operating conditions, one file per class/condition. Two leave-condition-out evaluations, not five distinct conditions. No independent specimen IDs. Original repository CWRU copies are excluded.',window_samples=4096,sampling_rate_hz=None,sampling_note='Sampling rate is not unambiguously documented; normalized frequency features avoid assuming a value. Header sample count and some internal labels are inconsistent; source filenames define classes and actual stored samples are used.'))
    mapping={'Health':'healthy','Chipped':'chipped','Miss':'missing_tooth','Root':'root_crack','Surface':'surface_wear'}
    for f in sorted((RAW/name).rglob('*.csv')):
        m=re.fullmatch(r'(Health|Chipped|Miss|Root|Surface)_(20_0|30_2)',f.stem);assert m,f.name
        # Sixteen original header lines; eight numeric channels and a trailing delimiter.
        x=pd.read_csv(f,sep='\t',skiprows=16,header=None,usecols=range(8)).to_numpy(dtype=np.float64)
        c.add(x[:,1:4],4096,mapping[m[1]],'condition_'+m[2],f.stem,m[2])
    c.save(src)

def mimii():
    name='MIMII';src=verified(name)
    c=Corpus(name,['normal','abnormal'],['microphone_0'],dict(license='CC BY-SA 4.0',group_split='leave_condition_out',condition_field='loads',group_unit='physical pump ID',group_caveat='Fixed 6dB SNR, pumps only, four physical machine IDs left out in turn. Other SNR versions/machine types are not additional datasets. Supervised fault classification of the supplied normal/abnormal labels; no claim to reproduce the original unsupervised anomaly protocol.',sampling_rate_hz=16000,window_seconds=10,channel_choice='First recorded microphone, fixed before evaluation.'))
    with zipfile.ZipFile(RAW/name/'6_dB_pump.zip') as z:
        for member in sorted(z.namelist()):
            if not member.endswith('.wav'):continue
            parts=Path(member).parts
            ids=[s for s in parts if re.fullmatch(r'id_\d+',s)];assert len(ids)==1,member
            label='abnormal' if 'abnormal' in parts else 'normal' if 'normal' in parts else None;assert label,member
            fs,x=wavfile.read(io.BytesIO(z.read(member)));assert fs==16000
            assert x.ndim==2 and x.shape[1]==8,(member,x.shape)
            c.add(x[:,0].astype(np.float64),160000,label,ids[0],member,ids[0])
    c.save(src)

def hydraulic():
    name='HYDRAULIC';src=verified(name)
    sensors=['PS1','PS2','PS3','PS4','PS5','PS6','EPS1','FS1','FS2','TS1','TS2','TS3','TS4','VS1']
    with zipfile.ZipFile(RAW/name/'hydraulic.zip') as z:
        members={Path(n).name:n for n in z.namelist()}
        with z.open(members['profile.txt']) as f:profile=np.loadtxt(f)
        assert profile.shape==(2205,5)
        blocks=[]
        for sensor in sensors:
            with z.open(members[sensor+'.txt']) as f:x=np.loadtxt(f)
            assert len(x)==2205
            blocks.append(np.concatenate([features(x[i:i+16]) for i in range(0,len(x),16)]))
    X=np.concatenate(blocks,axis=1); y=profile[:,2].astype(int)
    assert set(y)=={0,1,2}
    # Preserve every cycle of the same experimental component configuration.
    groups=np.array(['configuration_'+'_'.join(map(str,map(int,row[:4]))) for row in profile])
    c=Corpus(name,['no_pump_leakage','weak_pump_leakage','severe_pump_leakage'],sensors,dict(license='CC BY 4.0',group_split='group_holdout',group_unit='four-component experimental configuration',group_caveat='One rig; original independent run IDs are absent. All cycles with the same four-component configuration stay together, testing held-out configurations rather than unseen hardware. Healthy0 means no pump leakage, not that every component is healthy. Target and stability flag are never predictors. Virtual efficiency channels excluded.',window_seconds=60))
    c.X=[X];c.y=y.tolist();c.groups=groups.tolist();c.loads=['unspecified']*len(y);c.recordings=['cycle_'+str(i) for i in range(len(y))];c.positions=[0]*len(y)
    c.audit=[dict(recording='cycle_'+str(i),group=str(groups[i]),label=c.labels[y[i]],rows=1) for i in range(len(y))]
    c.save(src)

RUNNERS={'HUST':hust,'UORED':uored,'BRITO':brito,'PADERBORN':paderborn,'PMSM_STATOR':pmsm_stator,'KAIST':kaist,'MCC5':mcc5,'SEU':seu,'MIMII':mimii,'HYDRAULIC':hydraulic}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('names',nargs='+',choices=sorted(RUNNERS));args=ap.parse_args()
    for name in args.names:RUNNERS[name]()
