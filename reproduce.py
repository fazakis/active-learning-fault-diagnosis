"""Build one exhibit or the complete paper exhibit set; check against the delivered edition."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'generated'
CATALOG=json.loads((ROOT/'analysis/exhibits.json').read_text())
TABLE=r'\\begin\{table\*?\}.*?\\end\{table\*?\}'

def stages(key):
    source=CATALOG[key]['source'][0]
    if source=='descriptions':
        return ['components','descriptions']
    if source.startswith('checkpoint_'):
        return ['checkpoints']
    if source in ('secondary_tables',):
        return ['secondary']
    if source in ('rare',):
        return ['discovery']
    if source in ('replication_tables','discovery_curve'):
        return ['replication']
    if source in ('shift','robust'):
        return ['stress']
    if source.startswith('endpoint_') or source=='all_method_aulc_heatmaps':
        return ['effects_and_endpoints']
    return ['components','main_tables_and_curves']

def verified_exhibit(key):
    source,position=CATALOG[key]['source']
    if key.startswith('F'):
        pdf=OUT/(source+'.pdf')
        raster=subprocess.run(['pdftoppm','-r','120','-singlefile','-png',str(pdf)],check=True,capture_output=True).stdout
        expected=CATALOG[key]['png120_sha256']
        digest=hashlib.sha256(raster).hexdigest()
        output=OUT/(key+'.pdf')
        output.write_bytes(pdf.read_bytes())
    else:
        def table(name,index):
            return re.findall(TABLE,(OUT/(name+'.tex')).read_text(),re.S)[index]
        if source=='descriptions':
            tex=table(key,0)
        elif source=='statistics':
            a,b=table('omnibus',0),table('significant',0)
            tex=a[:a.rindex(r'\end{table')]+b[b.index(r'\begin{tabular}'):];tex=tex.replace('Friedman tests of the corpus-level rankings.', 'Overall and pairwise statistical comparisons of AULC.')
        else:
            tex=table(source,position)
        if key=='T6':
            tex=tex.replace('Fits per classifier','Fits each')
        rows=[' '.join(line.split()) for block in re.findall(r'\\begin\{tabular\}.*?\\end\{tabular\}',tex,re.S)
              for line in block.splitlines() if '&' in line]
        digest=hashlib.sha256('\n'.join(rows).encode()).hexdigest()
        expected=CATALOG[key]['rows_sha256']
        output=OUT/(key+'.tex')
        layout=(ROOT/'analysis/layouts'/(key+'.tex')).read_text()
        formatted=re.sub(r'@@ROW-(\d+)@@',lambda m:rows[int(m[1])],layout)
        if hashlib.sha256(formatted.encode()).hexdigest()!=CATALOG[key]['tex_sha256']:
            raise ValueError(f'{key}: final typeset table source differs')
        output.write_text(formatted)
    if digest!=expected:
        raise ValueError(f'{key}: {output.name} differs from the publication reference')
    print(f'{key}: verified',flush=True)

def main():
    key=Path(sys.argv[0]).stem if Path(sys.argv[0]).stem in CATALOG else (sys.argv[1] if len(sys.argv)>1 else 'all')
    keys=list(CATALOG) if key=='all' else [key]
    if any(k not in CATALOG for k in keys):
        raise SystemExit('Choose all, T1–T11, F1–F3, or S0–S50.')
    OUT.mkdir(exist_ok=True)
    order=dict.fromkeys(stage for k in keys for stage in stages(k))
    # The common table generator also writes early draft stress tables. Run it before the detailed panels.
    for stage in ('components','main_tables_and_curves','descriptions','effects_and_endpoints','checkpoints','stress','discovery','secondary','replication'):
        if stage in order:
            path=ROOT/('experiments/discovery/report.py' if stage=='replication' else f'analysis/{stage}.py')
            subprocess.run([sys.executable,str(path)],check=True,stdout=subprocess.DEVNULL)
    for k in keys:
        verified_exhibit(k)
    if key=='all':
        for name in ('checkpoint_macro_f1','checkpoint_schedule','full_pool','rare_paired','replication_paired',
                     'replication_discovery','holdout_ranks','bayesian_vs_random','rare_fault_discovery'):
            built='discovery' if name=='rare_fault_discovery' else name
            if (ROOT/'results'/(name+'.csv')).read_bytes() != (OUT/(built+'.csv')).read_bytes():
                raise ValueError(f'{name}.csv differs from the publication reference')
        print('All nine companion CSV files match byte for byte.')

if __name__=='__main__':
    main()
