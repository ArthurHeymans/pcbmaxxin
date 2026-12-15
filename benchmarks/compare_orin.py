"""Check progress between two one-round Orin runs, not manufacturing readiness."""

import argparse
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import check

BOARD = 'jetson-orin-baseboard'


def measure(root, balance_with=None):
    folder = root / BOARD
    run = check.read_report(folder / 'results.json')
    if (run['inputs'] != check.pins('antmicro.sha256') or run['rounds'] != 1
            or run['solver'] != 'negotiated' or run['ocean']['explicit_goals'] != 1884):
        raise ValueError(f'{folder}: expected the pinned one-round negotiated benchmark')
    # The default KiCad report can pick different representatives for the
    # same cluster of track errors, even when the tracks are identical.
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for suffix in ('.kicad_pro', '.kicad_dru'):
            check.stage(BOARD + suffix, folder / ('ocean' + suffix), scratch / ('ocean' + suffix))
        board = scratch / 'ocean.kicad_pcb'
        shutil.copyfile(folder / board.name, board)
        report = board.with_suffix('.json')
        subprocess.run(['kicad-cli', 'pcb', 'drc', '--format', 'json', '--severity-all',
                        '--all-track-errors', '--refill-zones', '-o', report, board],
                       check=True, timeout=1200)
        data = check.read_report(report)
        quality = None
        if balance_with:
            quality = check.quality(balance_with, board, 1200)
            metrics = check.read_report(board.with_suffix('.quality.json'))['metrics']
            quality['skew'] = {tuple(p['nets']): abs(p['trace_mm'][0] - p['trace_mm'][1])
                               for p in metrics['pair_candidates']
                               if not p['has_open'] and min(p['trace_mm']) > 0}
    findings = Counter(
        (v['severity'], v['type'], tuple(sorted((i['description'], i['pos']['x'], i['pos']['y'])
                                               for i in v['items'])))
        for v in data['violations'])
    opens = Counter()
    for issue in data['unconnected_items']:
        item = issue['items'][0]['description']
        net = re.search(r'\[(.+?)\]', item)
        if not net:
            raise ValueError(f'Cannot identify open net: {item}')
        opens[net[1]] += 1
    print(f"{root}: {run['ocean']['seconds']} s, {opens.total()} opens, {findings.total()} findings")
    return opens, findings, quality


def check_balance(before, after):
    # Missing measurements must not make a worst-pair statistic look better.
    for nets, skew in before['skew'].items():
        if nets not in after['skew'] or after['skew'][nets] > skew + 1e-5:
            raise SystemExit(f'Lost or worsened pair: {nets}')
    if not before['skew'] or not after['skew']:
        raise SystemExit('No measurable differential pairs')
    for key in ('vias', 'trace_mm', 'worst_mismatch_mm'):
        print(f'{key}: {before[key]} -> {after[key]}')
    if (after['vias'] >= before['vias'] or after['trace_mm'] > before['trace_mm']
            or max(after['skew'].values()) >= min(10.5, max(before['skew'].values()))):
        raise SystemExit('Expected fewer vias and lower worst mismatch below 10.5 mm without extra copper')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--balance-with', type=Path, metavar='BINARY',
                        help='Require better pair geometry instead of strictly fewer opens')
    args = parser.parse_args()
    old, baseline, before = measure(args.before, args.balance_with)
    new, current, after = measure(args.after, args.balance_with)
    if new - old or current - baseline:
        raise SystemExit(f'Added opens: {new - old}; added findings: {current - baseline}')
    if args.balance_with:
        check_balance(before, after)
    elif new.total() >= old.total():
        raise SystemExit('Expected fewer opens')
    if old == new:
        print('Open count unchanged on every net. No new findings.')
    else:
        print(f'Closed {old.total() - new.total()} opens across {len(old - new)} nets. No new findings.')
