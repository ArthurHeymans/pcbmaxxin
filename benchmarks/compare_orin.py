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


def measure(root):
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
        report = scratch / 'all.json'
        subprocess.run(['kicad-cli', 'pcb', 'drc', '--format', 'json', '--severity-all',
                        '--all-track-errors', '--refill-zones', '-o', report, board],
                       check=True, timeout=1200)
        data = check.read_report(report)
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
    return opens, findings


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    args = parser.parse_args()
    old, baseline = measure(args.before)
    new, current = measure(args.after)
    if new - old or current - baseline or new.total() >= old.total():
        raise SystemExit(f'Expected fewer opens without regressions. Added opens: {new - old}; '
                         f'added findings: {current - baseline}')
    print(f'Closed {old.total() - new.total()} opens across {len(old - new)} nets. No new findings.')
