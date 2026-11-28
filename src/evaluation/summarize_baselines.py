"""Create a portable comparison table from completed, linked baseline reports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(run):
    run = Path(run)
    validation = json.loads((run/'validation.json').read_text())
    selection = json.loads((run/'selection.json').read_text())
    test = json.loads((run/'test.json').read_text())
    if validation['status'] != 'completed' or test['status'] != 'completed':
        raise ValueError('Only completed reports can be summarized')
    if selection['validation_report_sha256'] != sha256(run/'validation.json') or test['selection_sha256'] != sha256(run/'selection.json'):
        raise ValueError('Experiment report links do not match')
    selected = {value['model_id'] for value in selection['selected'].values()}
    fields = ['phase','family','model_id','selected','k','users','positive_labels',
              'catalog_movies','recall','precision','ndcg','hit_rate']
    rows = []
    for phase,report in [('validation',validation),('test',test)]:
        if len({row['input_sha256'] for row in report['results']}) != 1:
            raise ValueError('Compared models used different input cohorts or candidates')
        for result in report['results']:
            spec = result['specification']
            for k,metrics in result['metrics'].items():
                rows.append(dict(phase=phase,family=spec['family'],model_id=spec['model_id'],
                    selected=str(spec['model_id'] in selected).lower(),k=int(k),users=result['users'],
                    positive_labels=result['positive_labels'],catalog_movies=result['catalog_movies'],**metrics))
    with (run/'comparison.csv').open('x',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args = parser.parse_args()
    rows = summarize(args.run)
    print(f'Wrote {len(rows)} measured comparison rows to {args.run / "comparison.csv"}')


if __name__=='__main__':
    main()
