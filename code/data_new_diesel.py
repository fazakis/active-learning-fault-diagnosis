"""Decode the released MATLAB table using SciPy's MAT5 element reader.

MAT5 function-workspace framing is documented in SciPy's object-reader issue
and matloader. We use the actual saved column names and verify every dimension.
No fault-severity column is a predictor.
"""
from pathlib import Path
import hashlib,io,json
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab._mio5 import varmats_from_mat

R=Path(__file__).resolve().parents[1]
RAW=R/'sources/data_work/raw/DIESEL/Features_2500RPM_60dB_full.mat'

def decode(path):
    outer=loadmat(path)
    assert outer['None']['s2'][0]==b'table'
    blob=outer['__function_workspace__'].tobytes()
    assert blob[2:4]==b'IM' and blob[4:8]==b'\0'*4
    mini=b'MATLAB 5.0 MAT-file'.ljust(124,b' ')+blob[:4]+blob[8:]
    elements=varmats_from_mat(io.BytesIO(mini))
    struct=loadmat(elements[0][1])['__function_workspace__']
    opaque=struct['MCOS'][0,0]
    cells=opaque['arr'][0].ravel()
    columns=[str(c.ravel()[0]) for c in cells[7].ravel()]
    data=np.column_stack([c.ravel() for c in cells[2].ravel()])
    assert data.shape==(int(cells[4][0,0]),int(cells[6][0,0]))==(3500,97)
    assert len(columns)==len(set(columns))==97
    assert columns[84:]==['DP']+[f'fcomp{i}' for i in range(1,7)]+[f'fcomb{i}' for i in range(1,7)]
    assert np.isfinite(data).all()
    return data,columns

def main():
    data,columns=decode(RAW);severity=data[:,84:]
    affected=severity>=1
    normal=(severity.max(1)<.1)
    assert np.all(affected.sum(1)[~normal]==1)
    y=np.zeros(len(data),int)
    y[affected[:,0]]=1
    y[affected[:,1:7].any(1)]=2
    y[affected[:,7:].any(1)]=3
    assert np.array_equal(np.bincount(y),[250,250,1500,1500])
    assert np.array_equal(y,np.repeat([0,1,2,3],[250,250,1500,1500]))
    # Keep identical simulation settings together; no invented physical run IDs.
    # All fault conditions/cylinders in each one-percentage-point severity band
    # stay together, preventing nearly identical severities from crossing splits.
    groups=[]
    for i,s in enumerate(severity):
        if y[i]==0:groups.append('normal_parameters_'+hashlib.sha256(s.tobytes()).hexdigest()[:20])
        else:groups.append('severity_band_'+str(int(np.floor(s.max()+1e-8))))
    out=R/'data/corpora';out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'DIESEL60dB.npz',X=data[:,:84].astype('float32'),y=y,groups=np.asarray(groups))
    metadata=dict(dataset='DIESEL60dB',title='3500-DEFault diesel-engine simulation, fixed60dB release',
        source='https://data.mendeley.com/datasets/k22zxz29kr/1',license='CC BY 4.0',synthetic=True,
        source_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),rows=3500,n_features=84,n_classes=4,
        features=columns[:84],excluded_predictors=columns[84:],
        label_mapping=['normal','intake pressure reduction','cylinder compression reduction','reduced fuel injection'],
        class_counts=np.bincount(y).tolist(),group_unit='simulation severity band; exact normal parameter vector',
        group_split='group_holdout',group_count=len(set(groups)),healthy_class=0,
        grouping='All faulty rows/cylinders sharing floor(severity+1e-8) stay together. Exact duplicate normal parameter vectors stay together. This is a simulator-parameter split, not physical machine/run evaluation.',
        group_caveat='Synthetic single-engine model at2500RPM; fixed60dB variant only. Parameter groups are not observed independent engines.',
        label_derivation='Saved DP,fcomp1..6,fcomb1..6 metadata: normal max<0.1; otherwise exactly one column>=1 identifies intake/compression/injection. Counts and saved row blocks independently agree:250/250/1500/1500.',
        source_note='Saved severity values run1.0..50.8 in0.2steps; release prose simplifies to1..50percent. Actual values retained for grouping; metadata is never a predictor.',
        decoding='SciPy MAT5 substream framing and varmats_from_mat; actual97 table column names,3500row size and13known metadata names verified. Extract first84numeric columns only.',
        decoder_references=['https://github.com/scipy/scipy/issues/22736','https://github.com/anntzer/matloader/blob/master/matloader/mio5.py'])
    metadata['canonical_sha256']=hashlib.sha256((out/'DIESEL60dB.npz').read_bytes()).hexdigest()
    (out/'DIESEL60dB.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:metadata[k] for k in ['dataset','rows','n_features','class_counts','group_count']}))

if __name__=='__main__':main()
