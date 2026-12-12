"""Run the same KiCad checks on original and generated boards, in isolated projects."""
import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
def pins(filename):
    return {name: digest for digest, name in (s.split(maxsplit=1) for s in (HERE/filename).read_text().splitlines())}


DEMOS = pins('demos.sha256')
PINS = pins('inputs.sha256') | DEMOS


def stage(name, src, dest):
    if hashlib.sha256(src.read_bytes()).hexdigest() != PINS[name]:
        raise ValueError(f'Unexpected input: {src}')
    shutil.copyfile(src, dest)


def read_report(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise RuntimeError(f'Cannot read report {path}') from error


def drc(board, baseline=None):
    report = board.with_suffix('.json')
    subprocess.run(['kicad-cli', 'pcb', 'drc', '--format', 'json', '--severity-all',
                    '--refill-zones', '-o', report, board], check=True, stdout=subprocess.DEVNULL)
    data = read_report(report)
    violations = collections.Counter(v['type'] for v in data['violations'])
    # UUIDs can change on export and can repeat across footprints. Do not
    # cancel a new error against a fixed error elsewhere on the board.
    errors = collections.Counter(
        (v['type'], tuple(sorted((i['description'], i['pos']['x'], i['pos']['y'])
                                 for i in v['items'])))
        for v in data['violations']
        if v['severity'] == 'error' or v['type'] in ('track_dangling', 'via_dangling')
    )
    added = collections.Counter()
    if baseline is not None:
        for (kind, _), count in (errors - baseline).items():
            added[kind] += count
    return {'unconnected': len(data['unconnected_items']), 'violations': violations,
            'new_errors': added}, errors


def reference_coverage(binary, board, net, timeout):
    # Never rely on stale saved fills from the routed input. Only KiCad
    # may rewrite the scratch copy; keep the measured export byte-exact.
    with tempfile.TemporaryDirectory(prefix='ocean-reference-') as tmp:
        snapshot = Path(tmp)/board.name
        for suffix in ('.kicad_pcb', '.kicad_pro', '.kicad_dru'):
            src = board.with_suffix(suffix)
            if src.is_file():
                shutil.copyfile(src, snapshot.with_suffix(suffix))
        subprocess.run(['kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board',
                        '--format', 'json', '-o', Path(tmp)/'fill.json', snapshot],
                       check=True, stdout=subprocess.DEVNULL, timeout=timeout)
        with (Path(tmp)/'inspect.json').open('w') as stream:
            subprocess.run([binary.resolve(), '--json', 'inspect', snapshot, '--reference-net', net],
                           check=True, stdout=stream, timeout=timeout)
        return read_report(Path(tmp)/'inspect.json')['reference']


def quality(binary, board, timeout, reference_net=None):
    # Inspect the exported file, not the pre-export routing graph. Keep
    # per-pair numbers so a change in coverage cannot hide in an average.
    raw = subprocess.check_output([binary.resolve(), '--json', 'inspect', board], timeout=timeout)
    try:
        inspection = json.loads(raw)
        metrics = inspection['metrics']
        pairs = metrics['pair_candidates']
    except (ValueError, KeyError) as error:
        raise RuntimeError(f'Inspector did not report pair geometry for {board}') from error
    opens = read_report(board.with_suffix('.json'))['unconnected_items']
    items = [i['description'] for issue in opens for i in issue['items']]
    for pair in pairs:
        pair['has_open'] = any(f'[{net}]' in item for net in pair['nets'] for item in items)
    eligible = [pair for pair in pairs if not pair['has_open'] and min(pair['trace_mm']) > 0]
    lengths = [abs(a-b) for a,b in (pair['trace_mm'] for pair in eligible)]
    copper = sum(sum(pair['trace_mm']) for pair in eligible)
    parallel = sum(sum(pair['parallel_mm']) for pair in eligible)
    reference = None
    if reference_net and eligible:
        reference = reference_coverage(binary, board, reference_net, timeout)
        inspection['reference'] = reference
    board.with_suffix('.quality.json').write_text(json.dumps(inspection, indent=2)+'\n')
    return {
        'layers': len(inspection['copper_layers']), 'footprints': metrics['footprint_count'],
        'trace_mm': round(metrics['routed_length_mm'], 3), 'vias': metrics['via_count'],
        'candidates': len(pairs), 'measured_pairs': len(eligible),
        'mean_mismatch_mm': round(sum(lengths)/len(lengths), 4) if lengths else None,
        'worst_mismatch_mm': round(max(lengths), 4) if lengths else None,
        'parallel_pct': round(100*parallel/copper, 2) if copper else None,
        'pair_vias': sum(sum(pair['vias']) for pair in eligible),
        'reference': reference,
    }


def run(args, name):
    folder = args.output.resolve() / name
    folder.mkdir(parents=True, exist_ok=False)
    src = args.boards / name
    if args.demo_root and name + '.kicad_pcb' in DEMOS:
        matches = list(args.demo_root.glob('*/' + name + '.kicad_pcb'))
        if len(matches) != 1:
            raise ValueError(f'Expected one {name} project under {args.demo_root}')
        src = matches[0].with_suffix('')
    if name == 'bl616cl-devboard' and not src.with_suffix('.kicad_pcb').exists():
        src = HERE.parent.parent / 'bl616cl' / name
    for ext in ('.kicad_dru', '.kicad_pro'):
        if src.with_suffix(ext).exists() and name+ext not in PINS:
            raise ValueError(f'Unpinned design rules: {src.with_suffix(ext)}')
    original = folder / 'original.kicad_pcb'
    stage(name+'.kicad_pcb', src.with_suffix('.kicad_pcb'), original)
    project = original.with_suffix('.kicad_pro')
    if name+'.kicad_pro' in PINS:
        pro = HERE/'ulx3s.kicad_pro' if name == 'ulx3s' else src.with_suffix('.kicad_pro')
        stage(name+'.kicad_pro', pro, project)
    if args.upgrade_copy:
        # Only the isolated copy may be rewritten. A legacy module is not a
        # board without pads. Normalize before measuring either side.
        subprocess.run(['kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board',
                        '--format', 'json', '-o', folder/'conversion.json', original],
                       check=True, stdout=subprocess.DEVNULL, timeout=args.timeout)
    original_report, baseline = drc(original)
    result = {'board': name, 'kicad': subprocess.check_output(['kicad-cli', 'version'], text=True).strip(),
              'original': original_report, 'solver': args.solver, 'escape_shift_mm': args.escape_shift_mm,
              'upgraded': args.upgrade_copy, 'rounds': args.rounds}
    if args.pair_gap is not None:
        result['pair_gap_mm'] = args.pair_gap
    if args.auto_feedback:
        result['auto_feedback'] = True
    if args.plane_snapshot:
        result['snapshot_sha256'] = hashlib.sha256(args.plane_snapshot.read_bytes()).hexdigest()
    if args.plane_feedback:
        result['feedback_sha256'] = [hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in args.plane_feedback]
    for engine in args.engines.split(','):
        if engine == 'original':
            continue
        out = folder / (engine+'.kicad_pcb')
        if project.exists():
            shutil.copyfile(project, out.with_suffix('.kicad_pro'))
        cmd = [args.binary.resolve(), engine, original, '-o', out]
        if engine == 'ocean':
            u, iters = (16, 360) if name == 'bl616cl-devboard' else (8, 300)
            cmd += ['--pitch', '0.25', '--universes', str(u), '--shove-iters', str(iters),
                    '--solver', args.solver, '--rounds', str(args.rounds)]
            if args.auto_feedback:
                cmd.append('--auto-feedback')
            if args.pair_gap is not None:
                cmd += ['--pair-gap', str(args.pair_gap)]
            if args.escape_shift_mm is not None:
                cmd += ['--escape-shift-mm', str(args.escape_shift_mm)]
            for path in args.plane_feedback:
                cmd += ['--plane-feedback', str(path.resolve())]
            if args.plane_snapshot:
                cmd += ['--plane-snapshot', str(args.plane_snapshot.resolve())]
        elif engine == 'freeroute':
            cmd += ['--passes', '12']
        else:
            raise ValueError(engine)
        # Only the router runs in this interval. In particular, do not
        # charge the independent KiCad refill to the routing CPU time.
        cpu = os.times()
        start = time.monotonic()
        with (folder/(engine+'.log')).open('w') as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=folder,
                           env=dict(os.environ, TMPDIR=str(folder)), timeout=args.timeout)
        elapsed = time.monotonic() - start
        end = os.times()
        cpu_seconds = end.children_user + end.children_system - cpu.children_user - cpu.children_system
        report, _ = drc(out, baseline)
        result[engine] = dict(report, seconds=round(elapsed, 2), cpu_seconds=round(cpu_seconds, 2),
                              sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        if engine == 'ocean' and args.repair_planes and (
            report['unconnected'] or report['new_errors']['starved_thermal']
        ):
            repaired = folder / 'repaired.kicad_pcb'
            with (folder/'repair.log').open('w') as log:
                subprocess.run([args.binary.resolve(), 'repair-planes', out, '-o', repaired],
                               check=True, stdout=log, stderr=subprocess.STDOUT, cwd=folder,
                               env=dict(os.environ, TMPDIR=str(folder)), timeout=args.timeout)
            final, _ = drc(repaired, baseline)
            result['repaired'] = dict(final, seconds=round(time.monotonic() - start, 2),
                                      sha256=hashlib.sha256(repaired.read_bytes()).hexdigest())
    if args.quality or args.pair_gap is not None or args.reference_net:
        for stage_name in ('original', 'ocean', 'repaired', 'freeroute'):
            if stage_name in result:
                result[stage_name]['quality'] = quality(args.binary, folder/(stage_name+'.kicad_pcb'),
                                                        args.timeout, args.reference_net)
    print(json.dumps(result, sort_keys=True), flush=True)
    (folder/'results.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return failed_check(result)


def failed_check(result):
    # The input is a reference. Every requested output must pass.
    ocean = result.get('repaired', result.get('ocean'))
    return any(report['unconnected'] or report['new_errors']
               for report in (ocean, result.get('freeroute')) if report is not None)


def feedback_cycle(args, name):
    """Cold route, contact survey, then branch refinement. Never reuse old reports."""
    started = time.monotonic()
    root = args.output.resolve() / name
    root.mkdir(parents=True, exist_ok=False)
    reports = []
    snapshot = None
    attempts = []
    for phase in ('cold', 'survey', 'refine'):
        trial = argparse.Namespace(**vars(args))
        trial.output = root / phase
        trial.plane_feedback = reports.copy()
        trial.plane_snapshot = snapshot
        failed = run(trial, name)
        folder = trial.output / name
        result = read_report(folder/'results.json')
        stage = 'repaired' if 'repaired' in result else 'ocean'
        final = result[stage]
        attempts.append({'phase': phase, 'stage': stage, 'router_seconds': result['ocean']['seconds'],
                         'unconnected': final['unconnected'], 'new_errors': final['new_errors']})
        if not final['unconnected']:
            break
        report = folder / (stage + '.json')
        reports.append(report)
        if phase == 'survey':
            # Zone positions are outline corners, not contacts. Save a
            # filled copy so the router can locate vias on distinct islands.
            # Only the unmodified benchmark report determines the score.
            opens = read_report(report)['unconnected_items']
            if any(sum(i['description'].startswith('Zone ') for i in v['items']) == 2 for v in opens):
                snapshot = folder / 'contacts.kicad_pcb'
                for ext in ('.kicad_pcb', '.kicad_pro', '.kicad_dru'):
                    source = folder / (stage + ext)
                    if source.exists():
                        shutil.copyfile(source, snapshot.with_suffix(ext))
                contacts = snapshot.with_suffix('.json')
                subprocess.run(['kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board',
                                '--format', 'json', '-o', contacts, snapshot],
                               check=True, stdout=subprocess.DEVNULL, timeout=args.timeout)
    summary = {'attempts': attempts, 'total_seconds': round(time.monotonic() - started, 2)}
    (root/'cycle.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)
    return failed


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='+', choices=[Path(f).stem for f in PINS if f.endswith('.kicad_pcb')])
    p.add_argument('--boards', type=Path, default=HERE/'boards')
    p.add_argument('--demo-root', type=Path, help='KiCad 10.0.8 demos directory, read only')
    p.add_argument('--binary', type=Path, default=HERE.parent/'target/release/pcbmaxxin')
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--engines', default='ocean', help='original, ocean, freeroute or comma-separated list')
    p.add_argument('--solver', choices=['auto', 'negotiated', 'classic'], default='auto')
    p.add_argument('--rounds', type=int, default=160)
    p.add_argument('--upgrade-copy', action='store_true', help='Normalize legacy inputs with KiCad on the staged copy')
    p.add_argument('--escape-shift-mm', type=float, help='Opt into a separate placement experiment')
    p.add_argument('--repair-planes', action='store_true')
    p.add_argument('--quality', action='store_true', help='Measure route geometry and named pair candidates')
    p.add_argument('--reference-net', help='Refill scratch copies to estimate adjacent reference copper on pairs')
    p.add_argument('--pair-gap', type=float, help='Refine complementary nets at this edge gap in mm; implies --quality')
    p.add_argument('--auto-feedback', action='store_true',
                   help='Reuse initial negotiation across KiCad feedback passes; time includes repair.')
    p.add_argument('--feedback-cycle', action='store_true',
                   help='Start cold and run up to two feedback passes with KiCad refill checks.')
    p.add_argument('--plane-snapshot', type=Path, help='Saved refill for zone-to-zone feedback')
    p.add_argument('--plane-feedback', type=Path, action='append', default=[],
                   help='KiCad JSON for a previous run at the same placement. Repeat for more reports.')
    p.add_argument('--timeout', type=int, default=1200)
    args = p.parse_args()
    if args.pair_gap is not None and (args.solver == 'classic' or 'ocean' not in args.engines.split(',')):
        p.error('--pair-gap requires negotiated Ocean routing')
    if args.auto_feedback:
        if (args.feedback_cycle or args.plane_feedback or args.repair_planes or args.engines != 'ocean'
                or args.escape_shift_mm is not None or args.solver == 'classic'):
            p.error('automatic feedback runs negotiated routing and repair together at fixed placement')
        args.solver = 'negotiated'
    if args.plane_snapshot and not args.plane_feedback:
        p.error('--plane-snapshot requires --plane-feedback')
    if args.feedback_cycle:
        if args.plane_feedback or args.engines != 'ocean' or args.escape_shift_mm is not None or args.solver == 'classic':
            p.error('feedback cycles require fixed placement and start without previous reports')
        args.solver = 'negotiated'
        args.repair_planes = True
    if args.plane_feedback and (len(args.names) != 1 or args.engines != 'ocean' or args.escape_shift_mm is not None):
        p.error('plane feedback requires one fixed-placement Ocean benchmark')
    args.output = args.output or Path(tempfile.mkdtemp(prefix='ocean-'))
    print(args.output, flush=True)
    failures = []
    check_board = feedback_cycle if args.feedback_cycle else run
    for name in args.names:
        try:
            if check_board(args, name):
                failures.append(name)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(f'{name}: {error}', flush=True)
            failures.append(name)
    if failures:
        raise SystemExit('Open connections, new errors or failed checks: '+', '.join(failures))
