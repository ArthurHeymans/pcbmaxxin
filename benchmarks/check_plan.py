"""Exercise verified plans against hash-pinned KiCad 10 demos and optional USB GbE."""
import argparse
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

from check import HERE, drc, read_report, stage


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo-root', required=True, type=Path)
    parser.add_argument('--binary', type=Path, default=HERE.parent/'target/release/pcbmaxxin')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cuda', action='store_true')
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument('--electrical-only', action='store_true', help='Only supply budget and class geometry')
    subset.add_argument('--preserve-only', action='store_true', help='Only fixed copper and CM5 trunk routing')
    parser.add_argument('--boards', type=Path, help='Also exercise USB GbE placement retry')
    args = parser.parse_args()
    root = args.output or Path(tempfile.mkdtemp(prefix='plan-'))
    print(root, flush=True)
    originals = {}

    def run(name, case, spec, reject=None, timeout=180):
        if name not in originals:
            folder = root/name
            folder.mkdir(parents=True, exist_ok=False)
            if name == 'usb_gbe':
                src = args.boards/name
            else:
                src, = args.demo_root.glob(f'*/{name}.kicad_pcb')
            original = folder/'original.kicad_pcb'
            for ext in ('.kicad_pcb', '.kicad_pro'):
                stage(name+ext, src.with_suffix(ext), original.with_suffix(ext))
            originals[name] = original, drc(original)[1]
        original, baseline = originals[name]
        out = original.with_name(case+'.kicad_pcb')
        plan = out.with_suffix('.plan.json')
        plan.write_text(json.dumps(spec, indent=2)+'\n')
        proc = subprocess.run([args.binary, 'plan', original, '--spec', plan, '-o', out],
                              capture_output=True, text=True, timeout=timeout, check=False)
        out.with_suffix('.log').write_text(proc.stderr)
        if reject:
            require(proc.returncode and reject in proc.stderr, f'{case}: expected {reject}: {proc.stderr[-500:]}')
            require(not out.exists() and not out.with_suffix('.kicad_pro').exists(), f'{case}: published rejected output')
            print(case, 'rejected as expected', flush=True)
            return {}
        require(proc.returncode == 0, f'{case}: {proc.stderr[-800:]}')
        out.with_suffix('.result.json').write_text(proc.stdout)
        report = read_report(out.with_suffix('.result.json'))
        require(report['verified'] and report['stages_seconds']['kicad'] > 0, f'{case}: missing verification')
        require(original.with_suffix('.kicad_pro').read_bytes() == out.with_suffix('.kicad_pro').read_bytes(),
                f'{case}: project changed')
        verified, _ = drc(out, baseline)
        require(not verified['unconnected'] and not verified['new_errors'], f'{case}: {verified}')
        print(case, report['tasks'], 'guided:', report['guided_routes'], flush=True)
        return report

    cm5 = 'CM5_MINIMA_3'
    if not args.electrical_only:
        plan = read_report(HERE/'cm5-preserve.json')
        held = plan['remaining']['route_except']
        run(cm5, 'overlap', {**plan, 'tasks': [{'route': {'kind': 'power', 'net': held[0]}}]},
            'specified twice')
        run(cm5, 'stitch-held', {**plan, 'stitch_nets': [held[0]]}, 'must name unlisted nets')
        run(cm5, 'shift-held', {**plan, 'shift_mm': 0.3}, 'cannot move parts')
        original = originals[cm5][0]

        def copper(path):
            # Include arcs and both multiline originals and one-line generated
            # records. Compare raw bytes, not just track and via counts.
            raw = path.read_bytes()
            names = {num: name.decode() for num, name in re.findall(rb'^\t\(net (\d+) "([^"]+)"\)$', raw, re.M)}
            records = re.findall(rb'(?ms)^\t\((?:segment|arc|via)\b(?: [^\n]*|\n.*?^\t\))', raw)
            by_net = {}
            for record in records:
                match = re.search(rb'\(net (\d+)\)', record)
                if not match:
                    raise RuntimeError(f'unidentified copper in {path}')
                by_net.setdefault(names[match[1]], []).append(record)
            return by_net

        before = copper(original)
        require(any(b'(width 3)' in r for r in before['M2_3V3']), 'missing power trunk')
        # Both plans must preserve the curved pairs and the supply feeding
        # U702, not just its output trunk. The sideband plan also freezes GND.
        paired = {n for n in before if n.endswith(('_P', '_N'))}
        rails = {'M2_3V3', '/PCIe-M2/M2_LX', '/PCIe-M2/FB', '+5V', '+3V3_PI', 'VBUS_USB2.0', '+BATT'}
        require(len(paired) == 36 and (paired | rails).issubset(held), 'incomplete CM5 protection')
        controls = {'/CM5/PCIE_PI.PWR_EN', '/CM5/PCIE_PI.nCLKREQ', '/CM5/PCIE_PI.nRST',
                    '/CM5/PCIE_PI.nWAKE', 'Net-(J701-SUSCLK)'}
        sideband = {'remaining': {'route_except': sorted(before.keys()-controls)}, 'tasks': []}
        for case, spec in [('sideband', sideband), ('protected', plan)]:
            result = run(cm5, case, spec, timeout=600)
            keep = spec['remaining']['route_except']
            require(result['preserved_nets'] == keep and not result['moved'], 'wrong retained nets or placement')
            output = original.with_name(case+'.kicad_pcb')
            after = copper(output)
            for name in keep:
                require(before[name] == after[name], f'{case}: changed {name} copper')
            report = output.with_suffix('.diff.json')
            with report.open('wb') as stream:
                subprocess.run([args.binary, 'diff', original, output, '--drc'], stdout=stream, timeout=180, check=True)
            diff = read_report(report)
            require(not diff['drc']['added'] and not diff['drc']['opens_after'], 'new findings after refill')
            changed = set(diff['changed_nets'])
            require(changed and not changed.intersection(keep), 'no reroute or touched a retained net')
            if case == 'sideband':
                require(changed == controls and result['stitch_vias'] == 0, 'unexpected sideband reroute')
            else:
                require('GND' in changed and result['stitch_vias'] > 0, 'missing GND repair with retained arcs')
                # Rerouted Default-class nets must honor the declared 0.15 mm width,
                # not inherit 0.13 mm from narrower preserved copper (#43).
                rerouted_segs = [r for n in changed for r in after[n] if r.startswith(b'(segment ')]
                require(rerouted_segs and not any(b'(width 0.13)' in r for r in rerouted_segs),
                        'protected: rerouted Default track shrank to 0.13 mm')
                require(any(b'(width 0.15)' in r for r in rerouted_segs),
                        'protected: missing declared 0.15 mm Default tracks')
            print(sum(len(before[n]) for n in keep), 'retained records,', len(changed), 'changed nets,',
                  result['stitch_vias'], 'ground stitches', flush=True)
        # Two retained tracks leave this net a diagonal lane with no slack.
        run('StickHub', 'lane', {'remaining': 'keep', 'tasks': [{'route': {'kind': 'signal', 'net': 'Net-(D16-1)'}}]})
        # The first refill finds a pour cut apart or a starved thermal.
        for name, case, width, nets in [
            ('StickHub', 'pocket', 0.15, ['/LC', '/LED1', '/LED4', '/LED5', '/LED7', '/XI', 'Net-(D15-1)',
                                          'Net-(U1-REXT)', 'Net-(U1-VBUS_SENSE)', 'Net-(U2-CAP)']),
            (cm5, 'pour', 0.15, ['/CM5/BL_GPIO24', '/CM5/DC_GPI25', '/CM5/MISO_GPIO19', '/CM5/RST_GPIO27',
                                 '/CM5/nRPIBOOT', '/USB/CC1', 'Net-(D605-K)', 'Net-(D606-K)',
                                 'Net-(J1-K_GREEN)', 'Net-(U701-ILIM)']),
            ('interf_u', 'thermal', 0.4, ['/BIT4', '/MA0', '/MA11', '/MD3', '/PC-A7', '/PC-DB2', '/PC-DB7',
                                          '/PC-WR', '/REF4', '/SEL_LPT']),
        ]:
            run(name, case, {'remaining': 'keep', 'tasks': [
                {'route': {'kind': 'group', 'nets': nets}, 'width_mm': width}]})
        if args.preserve_only:
            return

    # A 15 mm run at 0.6 mm is 25 squares. This is a geometry regression
    # limit, not a load or current rating for the demo.
    feed = {'kind': 'power', 'net': 'Net-(J1-Pin_1)', 'max_track_squares': 25}
    power = {'route': feed, 'max_vias': 1, 'width_mm': 0.6}
    supply = run('StickHub', 'feed', {'remaining': 'keep', 'tasks': [power]})['tasks'][0]
    require(0 < supply['track_squares'] <= feed['max_track_squares'] and
            abs(supply['track_squares'] * 0.6 - supply['trace_mm'][0]) < 1e-6, 'feed squares')
    run('StickHub', 'narrow-feed', {'remaining': 'keep', 'tasks': [
        {**power, 'width_mm': 0.15}]}, 'track squares')
    run('StickHub', 'poured-feed', {'remaining': 'keep', 'tasks': [
        {'route': {**feed, 'net': '+5V'}}]}, 'two pads and no pours')

    # Unlike +5V this switch node has exactly two pads. Its 5 mm local
    # pour is too small to be a routing plane, but still carries current.
    switch = {'kind': 'power', 'net': 'Net-(U2-SW)', 'max_track_squares': 100}
    run('One-Air-Max', 'local-pour', {'remaining': 'keep', 'tasks': [
        {'route': switch}]}, 'two pads and no pours')

    def widths(case, expected):
        # The pinned CM5 board uses numeric net IDs. The writer emits each
        # new track on one line. Measure the export, not the resolver's log.
        copper = (root/cm5/(case+'.kicad_pcb')).read_text()
        ids = {name: num for num, name in re.findall(r'^\t\(net (\d+) "([^"]+)"\)$', copper, re.M)}
        segments = re.findall(r'^\t\(segment .*?\(width ([\d.]+)\).*?\(net (\d+)\)\)$', copper, re.M)
        for name, width in expected.items():
            actual = {float(w) for w, num in segments if num == ids[name]}
            require(actual == {width}, f'{name}: expected {width}, got {actual}')

    # A matching suffix is not a pair declaration. These deliberately
    # independent tracks must not inherit the class's differential width.
    singles = {'/CM5/PCIE_PI.RX_P': 0.147, '/CM5/PCIE_PI.RX_N': 0.147, '/CM5/PCIE_PI.nWAKE': 0.147,
               '/CM5/ETH_PI.TRD0_P': 0.127, '/CM5/ETH_PI.TRD0_N': 0.127}
    run(cm5, 'classes', {'remaining': 'keep', 'tasks': [
        {'route': {'kind': 'group', 'nets': list(singles)}}]})
    widths('classes', singles)
    # Default nets may pass each other at 0.13 mm even when the same task
    # holds a class that needs 0.20 mm.
    run(cm5, 'mixed', {'remaining': 'keep', 'tasks': [{'route': {'kind': 'group', 'nets': ['/CM5/PWM', '/CM5/TACHO', '/CM5/PCIE_PI.nRST']}}]})
    # PCIe checks coupling at a conservative test gap, then at the class's
    # own 0.154 mm. Ethernet checks a different class width.
    pcie = {'kind': 'pair', 'nets': ['/CM5/PCIE_PI.TX_P', '/CM5/PCIE_PI.TX_N'],
            'gap_mm': 0.20, 'max_skew_mm': 1.0, 'equal_vias': True,
            'ribbon': {'tolerance_mm': 0.01, 'min_percent': 70}}
    eth = {'kind': 'pair', 'nets': ['/CM5/ETH_PI.TRD0_P', '/CM5/ETH_PI.TRD0_N'],
           'gap_mm': 0.25, 'max_skew_mm': 0.2, 'equal_vias': True}
    # The class declares a pair gap below its own 0.20 mm clearance.
    declared = {**pcie, 'gap_mm': 0.154, 'ribbon': {'tolerance_mm': 0.01, 'min_percent': 50}}
    for case, route, width in [('pcie-width', pcie, 0.14), ('pcie-gap', declared, 0.14), ('eth-width', eth, 0.13)]:
        result = run(cm5, case, {'remaining': 'keep', 'tasks': [{'route': route}]})['tasks'][0]
        require(result['skew_mm'] <= route['max_skew_mm'] and len(set(result['vias'])) == 1,
                case+' skew or via mismatch')
        if 'ribbon' in route:
            require(result['coupled_percent'] >= route['ribbon']['min_percent'], case+' coupling')
        widths(case, dict.fromkeys(route['nets'], width))
    # The standard benchmark compares blocking errors. Also catch new
    # warnings, especially isolated copper after refilling the changed board.
    for name, case in [('StickHub', 'feed'), (cm5, 'classes'), (cm5, 'pcie-width'), (cm5, 'pcie-gap'), (cm5, 'mixed'),
                       (cm5, 'eth-width')]:
        original = originals[name][0]
        exported = original.with_name(case+'.kicad_pcb')
        report = exported.with_suffix('.diff.json')
        with report.open('wb') as stream:
            subprocess.run([args.binary, 'diff', original, exported, '--drc'],
                           stdout=stream, timeout=180, check=True)
        findings = read_report(report)['drc']
        require(not findings['added'] and not findings['opens_after'], f'{case}: {findings}')

    # Declare supply and USB classes on the bare project and route it all.
    hub = originals['StickHub'][0]
    supply = hub.with_name('supply-input.kicad_pcb')
    supply.write_bytes(hub.read_bytes())
    project = read_report(hub.with_suffix('.kicad_pro'))
    settings = project['net_settings']
    base = settings['classes'][0]
    settings['classes'] += [{**base, 'name': 'Rail', 'track_width': 0.6}, {**base, 'name': 'USB'}]
    pairs = [f'{port}D{leg}' for port in ['/', *(f'/U{i}' for i in range(1, 8))] for leg in '+-']
    settings['netclass_patterns'] = [{'netclass': 'Rail', 'pattern': n} for n in ('+5V', 'VIN')] + [
        {'netclass': 'USB', 'pattern': n} for n in pairs]
    supply.with_suffix('.kicad_pro').write_text(json.dumps(project))
    def ocean(source, case, *options, reject=None):
        out = source.with_name(case+'.kicad_pcb')
        proc = subprocess.run([args.binary, '--json', 'ocean', source, '-o', out, *options],
                              capture_output=True, text=True, timeout=900, check=False)
        out.with_suffix('.log').write_text(proc.stderr)
        if reject:
            require(proc.returncode and reject in proc.stderr and not out.exists(),
                    f'{case}: expected {reject}: {proc.stderr[-500:]}')
            return out, {}
        require(proc.returncode == 0, f'{case}: {proc.stderr[-800:]}')
        out.with_suffix('.result.json').write_text(proc.stdout)
        return out, read_report(out.with_suffix('.result.json'))

    def tracks(path, name):
        # Generated records only: length and width of each straight track.
        copper = path.read_text()
        num = re.search(r'^\t\(net (\d+) "'+re.escape(name)+r'"\)$', copper, re.M)[1]
        records = re.findall(r'^\t\(segment \(start (\S+) (\S+)\) \(end (\S+) (\S+)\) \(width (\S+)\)'
                             r' \(layer "[^"]+"\) \(net '+num+r'\)\)$', copper, re.M)
        require(records, f'{name}: no exported tracks')
        return [(math.dist((x, y), (u, v)), w) for x, y, u, v, w in (map(float, r) for r in records)]

    ocean(supply, 'typo', '--pair-class', 'USB', '--pair-class', 'UBS', reject='"UBS"')
    # Widening a pair would undo the gap it was routed at.
    wide = hub.with_name('wide-input.kicad_pcb')
    wide.write_bytes(hub.read_bytes())
    settings['classes'][-1]['track_width'] = 0.3
    wide.with_suffix('.kicad_pro').write_text(json.dumps(project))
    ocean(wide, 'overlap-class', '--pair-class', 'USB', '--taper-class', 'USB', reject='would undo its gap')
    routed, result = ocean(supply, 'supply', '--taper-class', 'Rail', '--pair-class', 'USB')
    checked, _ = drc(routed, originals['StickHub'][1])
    require(not checked['unconnected'] and not checked['new_errors'], f'supply: {checked}')
    rails = {w['net']: w for w in result['widened']}
    before, after = rails['+5V']['track_squares']
    require(set(rails) == {'+5V', 'VIN'} and after < before / 2, f'supply: {rails}')
    exported = tracks(routed, '+5V')
    require(abs(sum(mm / w for mm, w in exported) - after) < 0.01 and max(w for _, w in exported) == 0.6,
            f'supply: export disagrees with {rails}')
    fits = {tuple(c['nets']): c['after'] for c in result['coupled']}
    require(len(fits) == 8 and any(f['coupled_percent'] >= 20 for f in fits.values()), f'supply: {fits}')
    for legs, fit in fits.items():
        lengths = []
        for name in legs:
            leg = tracks(routed, name)
            require({w for _, w in leg} == {0.15}, f'{name}: wrong exported width')
            lengths.append(sum(mm for mm, _ in leg))
        require(fit['at_width_percent'] > 99.9 and abs(abs(lengths[0]-lengths[1]) - fit['skew_mm']) < 0.001,
                f'{legs}: {fit}')
    print('supply', rails, fits, flush=True)
    # The CM5 input has 0.13 mm necks on Default nets. A new route must
    # still use the 0.15 mm that the class declares.
    bare, _ = ocean(originals[cm5][0], 'declared', '--rounds', '20')
    require({w for _, w in tracks(bare, '/CM5/PWM')} == {0.15}, 'Default width shrank to an input neck')
    if args.electrical_only:
        return

    ecc = 'ecc83-pp'
    bus = {'route': {'kind': 'bus', 'nets': ['Net-(P4-P1)', 'Net-(U1B-K)'], 'max_skew_mm': 0.2},
           'width_mm': 0.25, 'via': [0.7, 0.3]}
    result = run(ecc, 'bus', {'remaining': 'keep', 'tasks': [bus]})
    require(result['tasks'][0]['skew_mm'] <= 0.2, 'bus skew')
    timed = {**bus, 'route': {**bus['route'], 'max_skew_mm': 2},
             'timing': {'ps_per_mm': {'F.Cu': 6.2, 'B.Cu': 6.7}, 'via_ps': 8,
                        'package_ps': {'Net-(P4-P1)': 8}, 'max_skew_ps': 0.3}}
    metrics = run(ecc, 'timed', {'remaining': 'keep', 'tasks': [timed]})['tasks'][0]
    require(metrics['skew_mm'] > 1 and metrics['delay_skew_ps'] <= 0.3, 'missing package compensation')
    # The longest and middle members are 0.280 ps apart. Rounding the
    # short member up to its nearest lobe used to yield 0.309 ps overall.
    three = {'route': {'kind': 'bus', 'nets': ['/PC-DATA-IN', 'Net-(D11-A)', 'Net-(Q1-B)'],
                       'max_skew_mm': 60},
             'timing': {'ps_per_mm': {'F.Cu': 6, 'B.Cu': 6}, 'via_ps': 8, 'max_skew_ps': 0.3,
                        'package_ps': {'Net-(D11-A)': 241.985, 'Net-(Q1-B)': 127.412}}}
    metrics = run('pic_programmer', 'three', {'remaining': 'keep', 'tasks': [three]})['tasks'][0]
    times = [mm * 6 + ps for mm, ps in zip(metrics['trace_mm'], [0, 241.985, 127.412], strict=True)]
    require(max(times) - min(times) <= 0.3 and metrics['vias'] == [0, 0, 0], 'three-member delay spread')
    run(ecc, 'duplicate', {'remaining': 'keep', 'tasks': [bus, bus]}, 'specified twice')
    run(ecc, 'signal', {'remaining': 'keep', 'tasks': [
        {'route': {'kind': 'signal', 'net': 'Net-(P4-P1)'}, 'layers': ['B.Cu'], 'width_mm': 0.3, 'max_vias': 0},
        {'route': {'kind': 'power', 'net': 'GND'}, 'width_mm': 0.4}]})
    # The second group changes, then fails, then returns. A changed set
    # of selected nets invalidates even the apparently identical first task.
    two = read_report(root/ecc/'signal.plan.json')
    first, second = two['tasks']
    changed = {**two, 'tasks': [first, {**second, 'max_vias': 0}]}
    invalid = {**two, 'tasks': [first, {**second, 'layers': ['unknown']}]}
    requests = [two, changed, invalid, changed, {**two, 'tasks': [first]},
                {'remaining': 'route', 'tasks': [first]}, {**two, 'remaining': 'route'}]
    stream = subprocess.run([args.binary, 'preview', root/ecc/'original.kicad_pcb', '--stream'],
                            input=''.join(json.dumps(s)+'\n' for s in requests),
                            text=True, capture_output=True, timeout=60, check=True)
    try:
        replies = [json.loads(line) for line in stream.stdout.splitlines()]
    except ValueError as error:
        raise RuntimeError('invalid preview stream') from error
    require([r.get('reused_groups') for r in replies] == [0, 1, None, 2, 0, 0, 1], f'preview reuse: {replies}')
    require(all(r['verified'] is False for r in replies) and 'error' in replies[2]
            and replies[1]['tasks'] == replies[3]['tasks'], 'preview isolation')
    fresh = subprocess.run([args.binary, 'preview', root/ecc/'original.kicad_pcb', '--stream'],
                           input=json.dumps(requests[-1])+'\n', text=True, capture_output=True,
                           timeout=60, check=True)
    (root/ecc/'fresh.json').write_text(fresh.stdout)
    require(replies[-1]['tasks'] == read_report(root/ecc/'fresh.json')['tasks'], 'stale preview result')
    for backend in (['cpu', 'cuda'] if args.cuda else ['cpu']):
        result = run(ecc, backend, {'remaining': 'route', 'guide': backend, 'tasks': []})
        require(result['guided_routes'] > 0, f'{backend}: guide unused')
    if args.cuda:
        require((root/ecc/'cpu.kicad_pcb').read_bytes() == (root/ecc/'cuda.kicad_pcb').read_bytes(),
                'CPU and CUDA guides disagree on ECC83')

    pair = {'kind': 'pair', 'nets': ['/U6D+', '/U6D-'], 'gap_mm': 0.15,
            'max_skew_mm': 0.2, 'min_parallel_percent': 55}
    spec = {'remaining': 'keep', 'tasks': [{'route': pair, 'max_vias': 1,
            'reference': {'net': 'GND', 'min_percent': 70}}]}
    result = run('StickHub', 'incremental', spec)
    metrics = result['tasks'][0]
    require(metrics['skew_mm'] <= 0.2 and metrics['vias'] == [1, 1] and metrics['parallel_percent'] >= 55,
            'incremental pair geometry')
    require(max(metrics['longest_unbacked_segment_mm']) < 1 and max(metrics['largest_unbacked_region_mm']) > 2,
            'unbacked copper must remain contiguous across StickHub bends')
    run('StickHub', 'reject-split-gap', {'remaining': 'keep', 'tasks': [{'route': pair, 'reference': {
        'net': 'GND', 'min_percent': 70, 'max_unbacked_region_mm': 1}}]}, 'unbacked region')
    # StickHub uses numeric net IDs 29 and 30 and multiline route records.
    # Compare every untouched byte, including arcs and original UUIDs.
    original = (root/'StickHub/original.kicad_pcb').read_bytes()
    records = re.compile(rb'(?ms)^\t\((?:segment|arc|via)\n.*?^\t\)')
    expected = records.sub(lambda m: b'\t' if re.search(rb'\(net (29|30)\)', m[0]) else m[0], original)
    actual = (root/'StickHub/incremental.kicad_pcb').read_bytes()
    require(actual.startswith(expected[:expected.rfind(b')')]), 'unselected copper or placement changed')
    run('StickHub', 'reject', {**spec, 'tasks': [{'route': pair, 'max_vias': 0}]}, 'above limit')
    route = {**pair, 'nets': ['/U1D+', '/U1D-'], 'min_parallel_percent': 0}
    full = {'remaining': 'route', 'tasks': [{'route': route}]}
    run('StickHub', 'full', full)
    if args.cuda:
        run('StickHub', 'guided', {**full, 'guide': 'cuda'})
    ethernet = {'kind': 'pair', 'nets': ['/CM5/ETH_PI.TRD3_P', '/CM5/ETH_PI.TRD3_N'],
                'gap_mm': 0.20, 'max_skew_mm': 0.2}
    result = run('CM5_MINIMA_3', 'ethernet', {'remaining': 'keep', 'tasks': [
        {'route': ethernet, 'reference': {'net': 'GND', 'min_percent': 95}}]})
    metrics = result['tasks'][0]
    require(metrics['skew_mm'] <= 0.2 and min(metrics['reference_percent']) >= 95, 'CM5 pair or ground coverage')
    ribbon = {**ethernet, 'equal_vias': True,
              'ribbon': {'tolerance_mm': 0.001, 'min_percent': 50, 'max_uncoupled_mm': 21}}
    result = run('CM5_MINIMA_3', 'ribbon', {'remaining': 'keep', 'tasks': [
        {'route': ribbon, 'reference': {'net': 'GND', 'min_percent': 95}}]})
    fitted = result['tasks'][0]
    require(fitted['coupled_percent'] >= 50 and max(fitted['uncoupled_mm']) <= 21
            and fitted['parallel_percent'] > metrics['parallel_percent'] and fitted['vias'] == metrics['vias'],
            'CM5 spacing and parallelism')
    # The straight-only fitter reaches 46.67% on this matched bend.
    corner = {**ethernet, 'nets': ['/CM5/ETH_PI.TRD0_P', '/CM5/ETH_PI.TRD0_N'],
              'ribbon': {'tolerance_mm': 0.001, 'min_percent': 48}}
    reference = {'net': 'GND', 'min_percent': 95, 'anchored': True, 'max_return_via_mm': 1,
                 'max_unbacked_segment_mm': 0.5}
    impedance = {'target_ohm': 100, 'tolerance_percent': 5, 'min_layer_reference_percent': 70}
    task = {'route': corner, 'reference': reference, 'microstrip': impedance}
    metrics = run('CM5_MINIMA_3', 'corner', {'remaining': 'keep', 'tasks': [task]})['tasks'][0]
    require(metrics['coupled_percent'] >= 48 and metrics['skew_mm'] <= 0.2, 'CM5 coupled bend')
    require(metrics['anchored_islands'] < metrics['reference_islands']
            and all(len(v) == 1 and v[0] <= 1 for v in metrics['return_via_mm']), 'CM5 via returns')
    require(all(set(leg) == {'F.Cu', 'B.Cu'} and min(leg.values()) >= 70
                for leg in metrics['layer_reference_percent']), 'CM5 layer coverage')
    models = metrics['nominal_microstrip']
    require(set(models) == {'F.Cu', 'B.Cu'} and all(95 <= m['estimate']['ohm'] <= 105
            for m in models.values()), 'CM5 differential impedance')
    run('CM5_MINIMA_3', 'reject-impedance', {'remaining': 'keep', 'tasks': [
        {**task, 'microstrip': {**impedance, 'target_ohm': 75}}]}, 'ohm outside')
    run('CM5_MINIMA_3', 'reject-layer', {'remaining': 'keep', 'tasks': [
        {**task, 'microstrip': {**impedance, 'min_layer_reference_percent': 95}}]}, 'anchored coverage')
    run('CM5_MINIMA_3', 'reject-return', {'remaining': 'keep', 'tasks': [
        {**task, 'reference': {**reference, 'max_return_via_mm': 0.6}}]}, 'no GND via')
    if args.boards:
        result = run('usb_gbe', 'retry', {'remaining': 'route', 'tasks': [], 'shift_mm': 0.3})
        require({m['ref'] for m in result['moved']} == {'R2', 'R3', 'R11'}, 'unexpected movement')


if __name__ == '__main__':
    main()
