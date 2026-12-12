"""Write a reader's table of scores, fitting costs and decoding costs from the verified external run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

PREFIX = 'work/external35b/'
PROTOCOL = '31a3a4ecb1e8c38d66bc86d04451a6ec3b245c54dde233caf13ca86d9a2602eb'
LEDGER_SHA256 = '46503744b4c1afde5140b887877aeacb9ec601f5fa8be194d2aace1a8e221706'
COLUMNS = [
    'Model', 'Edited projections', 'Rank per matrix', 'Training draw',
    'Medium problems passed', 'Medium problems tested', 'Hard problems passed', 'Hard problems tested',
    'Total problems passed', 'Total problems tested', 'Answers reaching the decoding limit',
    'Total decoding decisions', 'Generation time in seconds', 'Grafted model fit time in seconds', 'Stored factor coefficients',
]
METHODS = [
    ('parent', 'Unedited 35B', 'None', ''),
    ('dgme16', 'DGME 16', 'Final shared expert output', 16),
    ('lora8', 'Attention LoRA 8', 'Attention query and value', 8),
    ('lora16', 'Attention LoRA 16', 'Attention query and value', 16),
    ('site_lora16', 'Same-site LoRA 16', 'Final shared expert output', 16),
]


def result_rows(archive):
    ledger = archive.read('ARCHIVE-SHA256.json')
    if hashlib.sha256(ledger).hexdigest() != LEDGER_SHA256:
        raise ValueError('This archive has a different evidence manifest')
    hashes = json.loads(ledger)
    def verified_json(name):
        data = archive.read(PREFIX + name)
        if hashlib.sha256(data).hexdigest() != hashes[PREFIX + name]:
            raise ValueError(f'Checksum failed for {name}')
        return json.loads(data)
    result = verified_json('scored/summary.json')
    closure = verified_json('export/complete.json')
    if closure['protocol'] != PROTOCOL or result['protocol'] != PROTOCOL or result['closed'] is not True or result['problems'] != 24:
        raise ValueError('This table requires the complete, registered external benchmark')
    for key, name, target, rank in METHODS:
        for draw in (('shared',) if key == 'parent' else ('A','B')):
            record = result['methods'][f'{draw}/{key}']
            m, h, total = [record[k] for k in ('Medium','Hard','all')]
            if (m['n'], h['n'], total['n']) != (12,12,24) or m['passes'] + h['passes'] != total['passes']:
                raise ValueError(f'Incomplete task counts for {draw}/{key}')
            fit_seconds, coefficients = '', 0
            if key != 'parent':
                fit = verified_json(f'export/fits/{draw}/{key}/fit.json')
                fit_seconds = round(fit['seconds'], 3)
                coefficients = fit['stored_factor_coefficients'] if key == 'dgme16' else fit['trainable_parameters']
            yield [name, target, rank, 'Shared baseline' if key == 'parent' else draw,
                   m['passes'], m['n'], h['passes'], h['n'], total['passes'], total['n'], total['capped'],
                   total['steps'], round(total['seconds'], 3), fit_seconds, coefficients]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Completed external coding data archive')
    parser.add_argument('--output', type=Path, help='CSV filename; defaults to standard output')
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        data = list(result_rows(z))
    if args.output:
        with args.output.open('w', encoding='utf-8', newline='') as f:
            csv.writer(f, lineterminator='\n').writerows([COLUMNS, *data])
    else:
        csv.writer(sys.stdout, lineterminator='\n').writerows([COLUMNS, *data])


if __name__ == '__main__':
    main()
