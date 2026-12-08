"""Replay the published design locally, optionally limiting it to a matched subset."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from worker import run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module')
    parser.add_argument('--dataset')
    parser.add_argument('--family')
    parser.add_argument('--fold', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--method', nargs='+')
    args = parser.parse_args()
    jobs = json.loads((ROOT / 'design.json').read_text())['jobs']
    out = ROOT / 'replay'
    out.mkdir(exist_ok=True)
    count = 0
    for job in jobs:
        if any(value is not None and job[key] != value for key, value in vars(args).items() if key != 'method'):
            continue
        if args.method and job['method'] not in args.method:
            continue
        count += 1
        target = out / (job['id'] + '.json')
        if not target.is_file():
            result = run(job, out)
            temporary = target.with_suffix('.tmp')
            temporary.write_text(json.dumps(result))
            temporary.replace(target)
        print(job['id'], flush=True)
    if not count:
        parser.error('No supported run matches these filters.')

if __name__ == '__main__':
    main()
