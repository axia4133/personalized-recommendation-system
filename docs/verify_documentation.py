"""Check documentation against committed evidence without loading real holdout data."""
import csv
import hashlib
import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads((ROOT / path).read_text())


class TableCells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells = []
        self.active = False

    def handle_starttag(self, tag, attrs):
        self.active = tag == 'td'

    def handle_endtag(self, tag):
        if tag == 'td':
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.cells.append(data)


def anchors(text):
    found = set()
    for line in text.splitlines():
        if line.startswith('#'):
            title = line.lstrip('#').strip().lower()
            found.add(re.sub(r'[^\w\- ]', '', title).replace(' ', '-'))
    return found


def main():
    files = ['README.md', 'data/README.md', 'docs/architecture.md',
             'docs/serving.md', 'docs/reproduction.md', 'docs/results.md',
             'docs/portfolio.md', 'docs/milestone10.md', 'docs/figures/README.md']
    links = 0
    for name in files:
        path = ROOT / name
        text = path.read_text()
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if '://' in target or target.startswith('mailto:'):
                continue
            address, _, fragment = target.partition('#')
            destination = (path.parent / unquote(address)) if address else path
            require(destination.exists(), f'Missing target: {name}: {target}')
            if fragment and destination.suffix == '.md':
                require(fragment in anchors(destination.read_text()),
                        f'Missing heading: {name}: {target}')
            links += 1
        require(all(line == line.rstrip() for line in text.splitlines()),
                f'Trailing whitespace: {name}')

    comparison = ROOT / 'experiments/research/2026-11-28-v1/comparison.csv'
    with comparison.open(newline='') as handle:
        rows = [row for row in csv.DictReader(handle)
                if row['stage'] == 'confirmatory_2022' and row['k'] == '20']
    require(len(rows) == 4, 'Expected four frozen comparison rows')
    table = TableCells()
    table.feed((ROOT / 'README.md').read_text().split('<!-- confirmation-table:start -->')[1]
               .split('<!-- confirmation-table:end -->')[0])
    expected = []
    for label, model in [('Feature-only two-tower', 'no_ids_seed42'),
                         ('Restricted-reference cosine', 'cosine_n40_w0.9'),
                         ('Logistic matrix factorization', 'mf_d16'),
                         ('Positive-count popularity', 'popularity_positive_count')]:
        row = next(row for row in rows if row['model_id'] == model)
        require(row['users'] == '5576' and row['positive_labels'] == '105760',
                'Comparison cohort differs')
        expected += [label] + [f'{float(row[key]):.6f}' for key in
                              ('recall', 'precision', 'ndcg', 'hit_rate')]
    require(table.cells == expected, 'README metrics differ from committed CSV')

    confirmation = read_json('experiments/research/2026-11-28-v1/confirmation.json')
    for name, sha in confirmation['code_sha256'].items():
        require(digest(ROOT / name) == sha, f'Frozen model/config/SQL changed: {name}')
    final = read_json('experiments/serving/2026-11-28-v1/final_verification.json')
    for name, sha in final['reports_sha256'].items():
        require(digest(ROOT / 'experiments/serving/2026-11-28-v1' / name) == sha,
                f'Serving evidence changed: {name}')
    figure = read_json('docs/figures/provenance.json')
    require(digest(comparison) == figure['source_sha256'], 'Figure input changed')
    for name, sha in figure['figures_sha256'].items():
        require(digest(ROOT / 'docs/figures' / name) == sha, f'Figure changed: {name}')
    require(final['complete_suite_tests_passed'] == 594, 'Historical test-count mismatch')
    require(f"{final['latest_pinned_container_http_p95_ms']:.2f} ms" in
            (ROOT / 'README.md').read_text(), 'README latency differs from record')
    changes = subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'],
                                      cwd=ROOT, text=True).splitlines()
    require(not any(path.startswith(('src/', 'sql/', 'configs/', 'experiments/', 'tests/'))
                    or path in {'docker-compose.yml', 'requirements.txt', 'requirements-lock.txt'}
                    for path in changes), 'M10 changed frozen implementation/evidence')
    print(f'Passed: {len(files)} Markdown files, {links} local links/anchors, '
          '16 table metrics, frozen source hashes, serving evidence hashes, '
          'figure provenance, historical test count, and latency.')


if __name__ == '__main__':
    main()
