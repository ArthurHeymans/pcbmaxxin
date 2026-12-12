"""Compare emitted pair geometry for the same boards, not just averages."""
import argparse
from pathlib import Path

from check import read_report


def load(folder):
    report = read_report(folder/'results.json')
    stage = 'repaired' if 'repaired' in report else 'ocean'
    data = read_report(folder/(stage+'.quality.json'))
    pairs = {tuple(p['nets']): p for p in data['metrics']['pair_candidates']
             if not p['has_open'] and min(p['trace_mm']) > 0}
    return report[stage], pairs


def costs(pair):
    a, b = pair['trace_mm']
    v, w = pair['vias']
    # Lower is better for each item, including the uncoupled fraction.
    return {'longest': max(a, b), 'mismatch': abs(a-b), 'vias': v+w,
            'via imbalance': abs(v-w), 'unpaired': 1-sum(pair['parallel_mm'])/(a+b)}


def check_board(before, after):
    control, old = load(before)
    candidate, new = load(after)
    failures = []
    if candidate['unconnected'] > control['unconnected']:
        failures.append('more opens')
    for key, count in candidate['new_errors'].items():
        if count > control['new_errors'].get(key, 0):
            failures.append(f'more {key}')
    for key in old.keys() - new.keys():
        failures.append(f'{key}: lost measured pair')
    changed = 0
    for key in sorted(old.keys() & new.keys()):
        a, b = costs(old[key]), costs(new[key])
        for metric, value in b.items():
            if value > a[metric] + 1e-5:
                failures.append(f'{key}: {metric} {a[metric]:.5f} -> {value:.5f}')
        changed += any(b[m] < a[m] - 1e-5 for m in b)
    if not old:
        failures.append('no measured pair in control')
    print(f'{after.name}: {changed}/{len(old)} improved, {len(failures)} regressions or missing checks')
    for issue in failures:
        print(f'  {issue}')
    return not failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('boards', nargs='+')
    args = parser.parse_args()
    try:
        results = [check_board(args.before/name, args.after/name) for name in args.boards]
    except (RuntimeError, KeyError) as error:
        parser.error(f'{error}. Run both checks with --quality first.')
    if not all(results):
        raise SystemExit(1)
