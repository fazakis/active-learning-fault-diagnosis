"""Compare every Macro-F1 checkpoint, not only the final score, on a CPU."""
from pathlib import Path
import csv
import gzip
import json
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
methods = ['random', 'margin', 'qbc_js', 'coreset', 'falcun', 'typiclust', 'margin_coreset', 'gain_herding']
(root / 'data').mkdir(exist_ok=True)
shutil.copyfile(root/'examples/AI4I_f0.npz', root/'data/AI4I_f0.npz')
subprocess.run([sys.executable, str(root/'code/prepare_adapter.py')], check=True)
subprocess.run([sys.executable, str(root/'run.py'), '--dataset','AI4I','--module','main',
                '--family','LR','--fold','0','--seed','1109','--method',*methods], check=True)
with gzip.open(root/'results/checkpoints.csv.gz','rt') as file:
    rows = { (r['method'],int(r['step'])):float(r['macro_f1']) for r in csv.DictReader(file)
             if r['module']=='main' and r['dataset']=='AI4I' and r['family']=='LR'
             and r['fold']=='0' and r['seed']=='1109' and r['method'] in methods}
for m in methods:
    result = json.loads((root/'replay'/f'main_AI4I_LR_0_1109_{m}_clean__.json').read_text())
    errors = [abs(row['macro_f1']-rows[m,i]) for i,row in enumerate(result['rows'])]
    assert len(errors)==11 and max(errors)<1e-12,(m,errors)
    print(f"{m}: {len(errors)} checkpoints, max absolute error {max(errors):.3g}, final {result['rows'][-1]['macro_f1']:.9f}")
