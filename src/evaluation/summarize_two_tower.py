"""Produce an aggregate DEVELOPMENT VALIDATION comparison, never test results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def summarize(run):
    run=Path(run)
    report=json.loads((run/'validation.json').read_text())
    selection=json.loads((run/'selection.json').read_text())
    digest=hashlib.sha256((run/'validation.json').read_bytes()).hexdigest()
    if report['status']!='completed' or report['phase']!='development_validation_only':
        raise ValueError('Only completed development validation can be summarized')
    if selection['validation_report_sha256']!=digest or selection['confirmatory_test_result'] is not None:
        raise ValueError('Report linkage or validation-only interpretation differs')
    fingerprints={row['input_sha256'] for row in report['results']}
    targets={row['truth_sha256'] for row in report['results']}
    if len(fingerprints)!=1 or len(targets)!=1:
        raise ValueError('Tower checkpoints did not use identical inputs and truth')
    rows=[]
    for result in report['results']:
        for k,metrics in result['metrics'].items():
            rows.append({'split':'development_validation_2020','family':'two_tower',
                'model_id':result['model_id'],'selected':str(result['model_id']==selection['selected_model_id']).lower(),
                'k':int(k),'users':result['users'],'positive_labels':result['positive_labels'],**metrics})
    for result in report['references']['results']:
        if result['input_sha256'] not in fingerprints or result['truth_sha256'] not in targets:
            raise ValueError('Baseline reference input/truth differs from the tower comparison')
        for k,metrics in result['metrics'].items():
            rows.append({'split':'development_validation_2020','family':result['specification']['family'],
                'model_id':result['specification']['model_id'],'selected':'archived_baseline_winner',
                'k':int(k),'users':result['users'],'positive_labels':result['positive_labels'],**metrics})
    fields=['split','family','model_id','selected','k','users','positive_labels','recall','precision','ndcg','hit_rate']
    with (run/'comparison.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    rows=summarize(args.run)
    print(f'Wrote {len(rows)} development-validation comparison rows')


if __name__=='__main__':
    main()
