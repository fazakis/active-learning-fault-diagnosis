"""Download the original research data, extract fixed features and replay the study splits."""
import argparse
from pathlib import Path
import hashlib
import json
import shutil
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'code'))
import data_new_features as features
import data_new_sources as sources
import data_new_diesel as diesel
import prepare_original as originals
from prepare_splits import prepare

def fetch(url, dest, sha):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
        return
    temporary = dest.with_suffix('.part')
    with urllib.request.urlopen(url,timeout=120) as response, temporary.open('wb') as out:
        shutil.copyfileobj(response, out)
    if hashlib.sha256(temporary.read_bytes()).hexdigest() != sha:
        raise ValueError(f'Original source checksum differs: {dest.name}')
    temporary.replace(dest)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='*', help='Corpus names; default: all fifteen')
    selected = parser.parse_args().datasets
    roster = json.loads((ROOT/'dataset_roster.json').read_text())['datasets']
    if set(selected) - set(roster):
        parser.error('Choose from '+', '.join(roster))
    selected = selected or roster
    raw = originals.RAW
    if set(selected) & {'PMSM','APS','AI4I'}:
        # These three small conversions share the original preparation function.
        base = 'https://archive.ics.uci.edu/static/public/'
        fetch(base+'601/ai4i+2020+predictive+maintenance+dataset.zip',raw/'ai4i.zip','f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252')
        fetch(base+'421/aps+failure+at+scania+trucks.zip',raw/'aps.zip','5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89')
        fetch('https://raw.githubusercontent.com/bachaabdelkabir/PMSM-inverter-fault-diagnosis/f4d5fa0fb883c875bb27066d4f4c2e7ea99f7dea/converted_dataset-2.csv',raw/'converted_dataset.csv','134d1e0abbcdbabcaf2fc7c02f95b4bf8d90bb8c3d1b7f97f66b7c807318288f')
        originals.originals()
        if 'APS' in selected:
            originals.materialize_aps_test()
    if 'CWRU' in selected:
        manifest = ROOT/'code/inventories/cwru.json'
        for record in json.loads(manifest.read_text()):
            fetch(record['url'],raw/'cwru'/record['file'],record['sha256'])
        shutil.copyfile(manifest,raw/'cwru/sources.json')
        originals.cwru()
    names = [name for name in selected if name in features.RUNNERS or name=='DIESEL60dB']
    if names:
        sources.run(['DIESEL' if n=='DIESEL60dB' else n for n in names])
        hashes = json.loads((ROOT/'code/inventories/source_sha256.json').read_text())
        for name in names:
            source_name = 'DIESEL' if name == 'DIESEL60dB' else name
            manifest = json.loads((sources.META/(source_name+'_verified.json')).read_text())
            if {r['name']:r['sha256'] for r in manifest['files']} != hashes[source_name]:
                raise ValueError(f'Raw data differ from the study: {name}')
            if name=='DIESEL60dB':
                diesel.main()
            else:
                features.RUNNERS[name]()
    prepare(selected=selected)

if __name__ == '__main__':
    main()

