"""Aggregate comparison tables from completed frozen research reports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def summarize(run):
    run=Path(run)
    validation=json.loads((run/'validation.json').read_text())
    selection=json.loads((run/'selection.json').read_text())
    if selection['validation_sha256']!=hashlib.sha256((run/'validation.json').read_bytes()).hexdigest():
        raise ValueError('Selection/validation links differ')
    stages=[('validation',validation['results'])]
    confirm=run/'confirmation.json'
    if confirm.exists():
        report=json.loads(confirm.read_text())
        if report['status']!='completed' or report['selection_sha256']!=hashlib.sha256((run/'selection.json').read_bytes()).hexdigest():
            raise ValueError('Confirmation/selection links differ')
        stages.append(('confirmatory_2022',report['results']))
    rows=[]
    for stage,results in stages:
        if len({row['input_sha256'] for row in results})!=1 or len({row['truth_sha256'] for row in results})!=1:
            raise ValueError('Compared models used different candidates or targets')
        for result in results:
            for k,metrics in result['metrics'].items():
                rows.append({'stage':stage,'model_id':result['model_id'],
                    'selected':str(result['model_id']==selection['selected']['model_id']).lower(),
                    'seed':result.get('seed','frozen'),'ablation':result.get('ablation','reference'),
                    'k':int(k),'users':result['users'],'positive_labels':result['positive_labels'],**metrics})
    columns=['stage','model_id','selected','seed','ablation','k','users','positive_labels','recall','precision','ndcg','hit_rate']
    with (run/'comparison.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();rows=summarize(args.run)
    print(f'Wrote {len(rows)} aggregate validation/confirmation rows')


if __name__=='__main__':
    main()
