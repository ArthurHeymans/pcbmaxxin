"""Check Ocean's verified alternatives on a directory of unrouted KiCad projects.

This runs a local KiCad comparison, not the PCBWorld engine. Per-board timeout
includes both the ordinary solve and quality attempts. Never filter failed rows.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any

from check import BLOCKING_WARNINGS, run_router


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(args, name, folder):
    source = args.boards / (name + '.kicad_pcb')
    if not source.is_file():
        return {'status': 'missing'}
    out = folder / 'ocean.kicad_pcb'
    row: dict[str, Any] = {'input': digest(source)}
    project = source.with_suffix('.kicad_pro')
    if project.is_file():
        row['project'] = digest(project)
    t0 = time.monotonic()
    error = run_router([args.binary, '--json', 'ocean', source, '--solver', 'negotiated',
                        '--quality', '--rounds', str(args.rounds), '-o', out],
                       folder, 'ocean', args.timeout)
    row['seconds'] = round(time.monotonic() - t0, 3)
    if error:
        row['status'] = error
        row['reason'] = (folder / 'ocean.log').read_text(errors='replace')[-500:]
        if out.exists():
            row['status'] = 'output on failure'
        return row
    data = json.loads((folder / 'ocean.summary.json').read_text())
    row.update(data['quality'])
    row['output'] = digest(out)
    if project.is_file() and digest(out.with_suffix('.kicad_pro')) != row['project']:
        raise ValueError('project changed')
    report = folder / 'refill.json'
    subprocess.run(['kicad-cli', 'pcb', 'drc', '--format', 'json', '--severity-all',
                    '--all-track-errors', '--refill-zones', '-o', report, out],
                   stdout=subprocess.DEVNULL, check=True, timeout=args.timeout)
    checked = json.loads(report.read_text())
    row['opens'] = len(checked['unconnected_items'])
    # A bare board may lack the vias that will anchor its fills. None of
    # those islands are acceptable on a completed quality route.
    row['blocking'] = collections.Counter(
        v['type'] for v in checked['violations']
        if v['severity'] != 'warning' or v['type'] in BLOCKING_WARNINGS or v['type'] == 'net_conflict'
    )
    if row['opens'] or row['blocking']:
        row['status'] = 'DRC regression'
        return row
    # Re-read physical copper rather than trusting the path and goal counts.
    raw = subprocess.check_output([args.binary, '--json', 'inspect', out], timeout=args.timeout)
    try:
        metrics = json.loads(raw)['metrics']
    except (ValueError, KeyError) as error:
        raise ValueError(f'Inspector did not report copper metrics for {out}') from error
    new = row['result']
    if (new['vias'] != metrics['via_count'] or
            abs(new['trace_mm'] - metrics['routed_length_mm']) > 0.01):
        raise ValueError('exported copper differs from quality report')
    old = row['baseline']
    if old and (new['vias'] > old['vias'] or new['trace_mm'] > 1.05 * old['trace_mm'] + 1e-6):
        raise ValueError('quality budget exceeded')
    row['status'] = 'clean'
    return row


def summary(rows):
    clean = [r for r in rows if r['status'] == 'clean']
    paired = [r for r in clean if r['baseline'] is not None]
    return {
        'boards': len(rows), 'status': collections.Counter(r['status'] for r in rows),
        'selection': collections.Counter(r['selected'] for r in clean),
        'paired': len(paired), 'recovered': len(clean) - len(paired),
        'improved': sum(r['result']['vias'] < r['baseline']['vias'] for r in paired),
        **{side: {key: sum(r[side][key] for r in paired) for key in ('vias', 'trace_mm')}
           for side in ('baseline', 'result')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('target/release/pcbmaxxin'))
    parser.add_argument('--boards', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=160)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    args.boards = args.boards.resolve(strict=True)
    args.output = args.output.resolve()
    names = args.names or sorted(f.stem for f in args.boards.glob('*.kicad_pcb'))
    if not names or len(set(names)) != len(names) or any(
            Path(n).name != n or n in ('', '.', '..') for n in names):
        parser.error('expected unique board stems')
    version = subprocess.check_output(['kicad-cli', 'version'], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'run.json').write_text(json.dumps({
        'kicad': version, 'binary': digest(args.binary), 'boards': names,
        'rounds': args.rounds, 'timeout': args.timeout}, indent=2))
    rows = []
    for name in names:
        folder = args.output / name
        folder.mkdir()
        try:
            row = measure(args, name, folder)
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
            row = {'status': 'check failed', 'reason': str(error)}
        row['board'] = name
        rows.append(row)
        (folder / 'result.json').write_text(json.dumps(row, indent=2))
        print(json.dumps(row), flush=True)
        tmp = args.output / 'progress.tmp'
        tmp.write_text(json.dumps(summary(rows), indent=2))
        tmp.replace(args.output / 'progress.json')
    return int(any(r['status'] != 'clean' for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())
