"""Run the same KiCad checks on original and generated boards, in isolated projects."""
import argparse
import collections
import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
def pins(filename):
    return {Path(name).name: digest for digest, name in (s.split(maxsplit=1) for s in (HERE/filename).read_text().splitlines())}


DEMOS = pins('demos.sha256')
PINS = pins('inputs.sha256') | DEMOS | pins('olimex.sha256') | pins('antmicro.sha256')


def stage(name, src, dest):
    if hashlib.sha256(src.read_bytes()).hexdigest() != PINS[name]:
        raise ValueError(f'Unexpected input: {src}')
    shutil.copyfile(src, dest)


def read_report(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise RuntimeError(f'Cannot read report {path}') from error


BLOCKING_WARNINGS = {'track_dangling', 'via_dangling', 'isolated_copper'}


def drc(board, baseline=None):
    report = board.with_suffix('.json')
    subprocess.run(['kicad-cli', 'pcb', 'drc', '--format', 'json', '--severity-all',
                    '--refill-zones', '-o', report, board], check=True, stdout=subprocess.DEVNULL,
                   timeout=1200)
    data = read_report(report)
    violations = collections.Counter(v['type'] for v in data['violations'])
    # UUIDs can change on export and can repeat across footprints. Multiple
    # islands of one zone also share its description and outline vertex.
    errors = collections.Counter(
        (v['type'], tuple(sorted((i['description'], i['pos']['x'], i['pos']['y'])
                                 for i in v['items'])))
        for v in data['violations']
        if v['severity'] == 'error' or v['type'] in BLOCKING_WARNINGS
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
        'signal_vias': metrics['signal_via_count'], 'power_vias': metrics['power_via_count'],
        'candidates': len(pairs), 'measured_pairs': len(eligible),
        'mean_mismatch_mm': round(sum(lengths)/len(lengths), 4) if lengths else None,
        'worst_mismatch_mm': round(max(lengths), 4) if lengths else None,
        'parallel_pct': round(100*parallel/copper, 2) if copper else None,
        'pair_vias': sum(sum(pair['vias']) for pair in eligible),
        'reference': reference,
    }


def run_router(cmd, folder, stage, timeout):
    # The router may spawn Java or KiCad. Killing only the parent leaves
    # those processes running during the next engine's timed interval.
    with contextlib.ExitStack() as stack:
        log = stack.enter_context((folder/(stage+'.log')).open('w'))
        stdout = log
        if stage == 'ocean':
            stdout = stack.enter_context((folder/'ocean.summary.json').open('w'))
        proc = stack.enter_context(subprocess.Popen(
            cmd, stdout=stdout, stderr=log, cwd=folder,
            env=dict(os.environ, TMPDIR=str(folder)), start_new_session=True,
        ))
        try:
            status = proc.wait(timeout=timeout)
        except BaseException as error:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            if isinstance(error, subprocess.TimeoutExpired):
                return 'timeout'
            raise
        return f'exit {status}' if status else None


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
    rules = []
    for ext in ('.kicad_pro', '.kicad_dru'):
        if name+ext in PINS:
            source = HERE/'ulx3s.kicad_pro' if name+ext == 'ulx3s.kicad_pro' else src.with_suffix(ext)
            stage(name+ext, source, original.with_suffix(ext))
            rules.append(ext)
    if args.upgrade_copy:
        # Only the isolated copy may be rewritten. A legacy module is not a
        # board without pads. Normalize before measuring either side.
        subprocess.run(['kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board',
                        '--format', 'json', '-o', folder/'conversion.json', original],
                       check=True, stdout=subprocess.DEVNULL, timeout=args.timeout)
    original_report, baseline = drc(original)
    result = {'board': name, 'kicad': subprocess.check_output(['kicad-cli', 'version'], text=True).strip(),
              'original': original_report, 'solver': args.solver, 'escape_shift_mm': args.escape_shift_mm,
              'upgraded': args.upgrade_copy, 'rounds': args.rounds, 'timeout_seconds': args.timeout,
              'inputs': {name+ext: PINS[name+ext] for ext in ['.kicad_pcb', *rules]}}
    if args.engines != 'original' or args.quality or args.reference_net:
        result['binary_sha256'] = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    if args.pair_gap is not None:
        result['pair_gap_mm'] = args.pair_gap
    if args.stitch_net:
        result['stitch_nets'] = args.stitch_net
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
        for ext in rules:
            shutil.copyfile(original.with_suffix(ext), out.with_suffix(ext))
        cmd = [args.binary.resolve(), engine, original, '-o', out]
        if engine == 'ocean':
            cmd.insert(1, '--json')
            u, iters = (16, 360) if name == 'bl616cl-devboard' else (8, 300)
            if args.gpu_wave:
                cmd.append('--gpu-wave')
                result['gpu_wave'] = True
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
        failure = run_router(cmd, folder, engine, args.timeout)
        elapsed = time.monotonic() - start
        if failure:
            result[engine] = {'seconds': round(elapsed, 2), 'failure': failure}
            continue
        end = os.times()
        cpu_seconds = end.children_user + end.children_system - cpu.children_user - cpu.children_system
        report, _ = drc(out, baseline)
        result[engine] = dict(report, seconds=round(elapsed, 2), cpu_seconds=round(cpu_seconds, 2),
                              verified_seconds=round(time.monotonic() - start, 2),
                              sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        if engine == 'ocean':
            summary = read_report(folder/'ocean.summary.json')['summary']
            goals = summary['routed_connections'] + summary['failed_connections']
            result[engine]['explicit_goals'] = goals
            result[engine]['search_seconds'] = round(summary['stage2_ms'] / 1000, 4)
            result[engine]['gpu_shove_seconds'] = round(summary['gpu_shove_ms'] / 1000, 4)
            if args.gpu_wave:
                waves = [dict(field.split('=', 1) for field in line.split()[1:])
                         for line in (folder/'ocean.log').read_text().splitlines() if line.startswith('[wave] ')]
                result[engine]['wave_universes'] = len(waves)
                result[engine]['wave_batches'] = sum(int(w['batches']) for w in waves)
                result[engine]['wave_failed'] = sum(int(w['failed']) for w in waves)
                result[engine]['wave_kernel_seconds'] = round(sum(float(w['kernel_ms']) for w in waves) / 1000, 4)
                if not waves or any(not int(w['batches']) or int(w['failed']) for w in waves):
                    result[engine]['failure'] = 'missing or failed GPU wave batches'
                    continue
            if not goals:
                result[engine]['failure'] = 'no explicit routing goals'
                continue
        if engine == 'ocean' and args.repair_planes and (
            report['unconnected'] or report['new_errors']['starved_thermal']
            or (args.stitch_net and report['new_errors']['isolated_copper'])
        ):
            repaired = folder / 'repaired.kicad_pcb'
            cmd = [args.binary.resolve(), 'repair-planes', out, '-o', repaired]
            for net in args.stitch_net:
                cmd.append('--stitch-net='+net)
            failure = run_router(cmd, folder, 'repair', args.timeout)
            if failure:
                result['repaired'] = {'seconds': round(time.monotonic() - start, 2), 'failure': failure}
                continue
            final, _ = drc(repaired, baseline)
            result['repaired'] = dict(final, seconds=round(time.monotonic() - start, 2),
                                      sha256=hashlib.sha256(repaired.read_bytes()).hexdigest())
    if args.quality or args.pair_gap is not None or args.reference_net:
        for stage_name in ('original', 'ocean', 'repaired', 'freeroute'):
            if stage_name in result and 'failure' not in result[stage_name]:
                result[stage_name]['quality'] = quality(args.binary, folder/(stage_name+'.kicad_pcb'),
                                                        1200, args.reference_net)
    print(json.dumps(result, sort_keys=True), flush=True)
    (folder/'results.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return failed_check(result)


def failed_check(result):
    # The input is a reference. Every requested output must pass.
    ocean = result.get('repaired', result.get('ocean'))
    return any('failure' in report or report['unconnected'] or report['new_errors']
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
        if 'failure' in final:
            attempts.append({'phase': phase, 'stage': stage, **final})
            break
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
    p.add_argument('--gpu-wave', action='store_true', help='Measure classic CUDA wavefront routing and require successful batches')
    p.add_argument('--rounds', type=int, default=160)
    p.add_argument('--upgrade-copy', action='store_true', help='Normalize legacy inputs with KiCad on the staged copy')
    p.add_argument('--escape-shift-mm', type=float, help='Opt into a separate placement experiment')
    p.add_argument('--repair-planes', action='store_true')
    p.add_argument('--stitch-net', action='append', default=[],
                   help='Allow floating fill stitches on this exact net during plane repair. Repeatable.')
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
    if args.timeout <= 0:
        p.error('--timeout must be positive')
    engines = args.engines.split(',')
    if len(set(engines)) != len(engines) or not set(engines) <= {'original', 'ocean', 'freeroute'}:
        p.error('supply each engine at most once: original, ocean, freeroute')
    if args.gpu_wave:
        if ('ocean' not in engines or args.solver == 'negotiated' or args.escape_shift_mm is not None
                or args.plane_feedback):
            p.error('--gpu-wave requires classic Ocean without negotiated feedback or placement shifts')
        args.solver = 'classic'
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
    if args.stitch_net and (not args.repair_planes or 'ocean' not in engines):
        p.error('--stitch-net requires --repair-planes with Ocean')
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
