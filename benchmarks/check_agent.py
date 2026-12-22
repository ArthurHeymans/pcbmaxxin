"""Exercise the public JSONL routing loop, including rollback and verified export."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from check import HERE, drc, stage
from check_plan import require
from check_repair import check_repair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, default=HERE.parent/'target/release/pcbmaxxin')
    p.add_argument('--demo-root', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--neo', type=Path, help='Optional 340/341 Neo6502 board with the A15 open')
    args = p.parse_args()
    root = args.output or Path(tempfile.mkdtemp(prefix='agent-'))
    root.mkdir(exist_ok=True, parents=True)
    print(root, flush=True)
    demo, = args.demo_root.glob('*/ecc83-pp.kicad_pcb')
    src = root/'original.kicad_pcb'
    for ext in ('.kicad_pcb', '.kicad_pro'):
        stage(demo.stem+ext, demo.with_suffix(ext), src.with_suffix(ext))
    out = root/'output.kicad_pcb'
    net = 'Net-(P4-P1)'
    task = {'route': {'kind': 'signal', 'net': net}, 'width_mm': 0.3,
            'prefer_layers': ['B.Cu'], 'via_cost': 400, 'max_vias': 0}

    def cli(*cmd):
        data = subprocess.check_output([args.binary, *cmd], text=True, timeout=180)
        try:
            return json.loads(data)
        except ValueError as err:
            raise RuntimeError(f'invalid JSON from {cmd}') from err

    def apply(*tasks):
        return {'op': 'apply', 'plan': {'remaining': 'keep', 'tasks': tasks}}

    def stream(commands, dest):
        proc = subprocess.run([args.binary, 'preview', src, '--stream', '--commit-output', dest],
                              input=''.join(json.dumps(c)+'\n' for c in commands), text=True,
                              capture_output=True, check=True, timeout=180)
        dest.with_suffix('.jsonl').write_text(proc.stdout)
        try:
            replies = [json.loads(s) for s in proc.stdout.splitlines()]
        except ValueError as err:
            raise RuntimeError('invalid JSONL response') from err
        require(len(replies) == len(commands), 'lost request')
        return replies

    # Changing the retained set changes the first task's obstacles. Repairs
    # must not reach those nets, including via an explicitly movable neighbor.
    fixed = 'Net-(P1-PM)'
    held = {'remaining': {'route_except': [fixed]}, 'tasks': [task]}
    other = {**held, 'remaining': {'route_except': ['Net-(U1B-K)']}}
    repair = {'op': 'repair', 'net': fixed, 'region_mm': [0, 0, 200, 200],
              'preserve_outside': True, 'budget_ms': 1000}
    dest = root/'held.kicad_pcb'
    explore = {'op': 'explore', 'net': fixed, 'max_movable_nets': 1, 'budget_ms': 1000, 'candidates': 1}
    replies = stream([other, other, held, repair, {**repair, 'net': net, 'movable_nets': [fixed]},
                      explore, {**explore, 'net': net, 'allowed_nets': [fixed]},
                      {**held, 'stitch_nets': ['GND']}, {'op': 'commit', 'revision': 3}], dest)
    require([r.get('reused_groups') for r in replies[:3]] == [0, 1, 0], 'stale retained obstacles')
    require(all('preserved by route_except' in r.get('error', '') for r in replies[3:7]),
            'repair could touch preserved copper')
    require('requires a KiCad refill' in replies[7].get('error', '') and replies[8]['verified']
            and replies[8]['preserved_nets'] == [fixed],
            'unexpected preview stitching or lost revision')
    require(fixed not in cli('diff', src, dest)['changed_nets'], 'stream commit touched a retained net')

    second = {'route': {'kind': 'power', 'net': 'GND'}, 'width_mm': 0.4}
    commands = [{'op': 'score'}, apply(task), {'op': 'diff'},
                apply({**task, 'via_cost': 0}), {'op': 'diff'},
                apply(second, {**task, 'priority': 10, 'corridor_mm': [0, 0, 500, 500]}),
                {'op': 'rollback'}, {'op': 'diff'}, {'op': 'verify', 'revision': 1},
                {'op': 'verify', 'revision': 3}, {'op': 'commit', 'revision': 3},
                {'op': 'commit', 'revision': 3}]
    r = stream(commands, out)
    require(all(x['ok'] == ('error' not in x) for x in r), 'ambiguous stream status')
    require(r[0]['total'] == cli('score', src)['total'], 'initial score differs')
    require(cli('score', src, '--drc')['drc_checked'], 'missing score refill')
    require(r[1]['revision'] == 1 and not r[1]['verified'], 'apply is speculative')
    require('error' in r[3] and r[2] == r[4], 'failed request changed state')
    require(r[5].get('tasks', [{}])[0].get('nets') == [net], f'priority: {r[5]}')
    require(r[6].get('rolled_back') and r[7]['revision'] == 3 and
            r[7]['changed_nets'] == r[2]['changed_nets'], 'rollback lost prior candidate')
    require('error' in r[8] and r[9]['verified'] and r[10]['verified'] and 'error' in r[11],
            f'verify or overwrite guard failed: {r[8:]}')
    diff = cli('diff', src, out, '--drc')
    require(not list(root.glob('*.kicad_prl')), 'analysis dirtied the input directory')
    require(list(diff['changed_nets']) == [net] and diff['delta']['bends'] < 0 and
            diff['delta']['vias'] == 0 and not diff['drc']['new_blocking'], 'quality regression')
    checked, _ = drc(out, drc(src)[1])
    require(not checked['new_errors'] and not checked['unconnected'], 'independent DRC failed')
    require(out.with_suffix('.kicad_pro').read_bytes() == src.with_suffix('.kicad_pro').read_bytes(),
            'export did not preserve project rules')
    # The input may change while a long-lived session is open. Do not write
    # the stale board or even its project file on a failed commit.
    stale = root/'stale.kicad_pcb'
    with subprocess.Popen([args.binary, 'preview', src, '--stream', '--commit-output', stale],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        print(json.dumps(apply(task)), file=proc.stdin, flush=True)
        applied = proc.stdout.readline()
        original = src.read_bytes()
        try:
            src.write_bytes(original+b'\n')
            rest, _ = proc.communicate('{"op":"commit","revision":1}\n', timeout=60)
            require(json.loads(applied)['ok'] and 'board or rules changed' in json.loads(rest)['error'],
                    'commit did not detect stale snapshot')
        except ValueError as err:
            raise RuntimeError('invalid stale-session reply') from err
        finally:
            src.write_bytes(original)
    require(not stale.exists() and not stale.with_suffix('.kicad_pro').exists(), 'published stale files')
    rejected = root/'rejected.kicad_pcb'
    bad = stream([apply({**task, 'layers': ['F.Cu']}), {'op': 'commit', 'revision': 1}], rejected)
    require('error' in bad[0] and 'error' in bad[1] and not rejected.exists(), 'published invalid plan')
    group = {'route': {'kind': 'group', 'nets': [net, 'Net-(U1B-K)']}, 'width_mm': 0.25}
    result = stream([apply(group)], root/'group.kicad_pcb')[0]
    require(result.get('tasks', [{}])[0].get('nets') == group['route']['nets'], f'group: {result}')
    # KiCad 10 writes quoted net names instead of numeric net IDs. A literal
    # backslash must survive a plan export and a second independent parse.
    escaped = root/'escaped.kicad_pcb'
    shutil.copyfile(src, escaped)
    shutil.copyfile(src.with_suffix('.kicad_pro'), escaped.with_suffix('.kicad_pro'))
    subprocess.run(['kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board',
                    '-o', escaped.with_suffix('.rpt'), escaped], check=True, timeout=180)
    escaped.write_text(escaped.read_text().replace(net, r'P4\\P1'))
    spec = root/'escape.json'
    spec.write_text(json.dumps(apply({**task, 'route': {'kind': 'signal', 'net': r'P4\P1'}})['plan']))
    solved = root/'solved.kicad_pcb'
    cli('--json', 'plan', escaped, '--spec', spec, '-o', solved)
    inventory = cli('score', solved)['nets']
    require(r'P4\P1' in inventory and 'P4P1' not in inventory, 'copper lost literal backslash')
    print('ECC83:', diff['delta'], 'preview seconds:', r[1]['preview_seconds'], flush=True)
    check_repair(args.binary, solved)
    if args.neo:
        probe = cli('explain', args.neo, '--net', '/A15')
        require(not probe['verified'] and any(not b.get('connected_by_tracks', True) for b in probe['branches']),
                'no disconnected branch found')
        require(any(b['net'] == '/A14' and b['examples_mm'] for b in probe['blockers']), 'missing blocker')
        request = apply({'route': {'kind': 'signal', 'net': '/A15'}})
        failed = subprocess.check_output([args.binary, 'preview', args.neo, '--stream', '--rounds', '8'],
                                         input=json.dumps(request)+'\n', text=True, timeout=60)
        try:
            reply = json.loads(failed)
        except ValueError as err:
            raise RuntimeError('invalid failure response') from err
        require(reply['blocked']['missing_branches'] and reply['suggested_request']['net'] == '/A15'
                and reply['revision'] == 0 and reply['blocked']['probe']['blockers'], 'missing failure context')
        # No supplied neighbors or coordinates. The winning window needs
        # three vias near SMD pads with 0.0508 mm local clearance.
        explore = {'op': 'explore', 'net': '/A15', 'max_movable_nets': 12,
                   'candidates': 1, 'budget_ms': 60000}
        search = subprocess.check_output([args.binary, 'preview', args.neo, '--stream', '--rounds', '110'],
                                         input=json.dumps(explore)+'\n', text=True, timeout=100)
        (root/'neo-explore.jsonl').write_text(search)
        try:
            report = json.loads(search)
        except ValueError as err:
            raise RuntimeError('invalid Neo6502 exploration response') from err
        require(report['ok'] and report['revision'] == 0 and not report['verified'] and
                len(report['candidates']) == 1, report)
        candidate = report['candidates'][0]
        repair = candidate['request']
        require(repair['op'] == 'repair' and repair['preserve_outside'] and
                len(repair['movable_nets']) <= explore['max_movable_nets'], repair)
        dest = root/'neo-rejected.kicad_pcb'
        commands = [repair, {'op': 'verify', 'revision': 1}, {'op': 'commit', 'revision': 1}]
        result = subprocess.check_output([args.binary, 'preview', args.neo, '--stream', '--rounds', '110',
                                          '--commit-output', dest], text=True, timeout=180,
                                         input=''.join(json.dumps(cmd)+'\n' for cmd in commands))
        (root/'neo.jsonl').write_text(result)
        try:
            preview, verify, commit = map(json.loads, result.splitlines())
        except ValueError as err:
            raise RuntimeError('invalid Neo6502 repair response') from err
        require(preview['ok'] and preview['missing_after'] == 0 and not preview['verified'], preview)
        require(candidate['geometry_id'] == preview['geometry_id'] and candidate['diff'] == preview['diff'],
                'replay changed Neo6502 copper')
        for reply in (verify, commit):
            require(not reply['ok'] and not reply['verified'] and reply['revision'] == 1 and
                    'isolated_copper' in reply['error'], reply)
        require(not list(root.glob('neo-rejected.*')), 'published a rejected repair or sidecar')
        print('Neo6502: local repair', preview['attempts'][-1], preview['preview_seconds'], flush=True)

        dest = root/'neo-refined.kicad_pcb'
        refine = {'op': 'refine_zones', 'revision': 1, 'budget_ms': 60000}
        commands = [repair, {'op': 'diff'}, dict(refine, revision=0), dict(refine, budget_ms=1),
                    {'op': 'diff'}, refine, {'op': 'commit', 'revision': 1},
                    {'op': 'verify', 'revision': 2}, {'op': 'commit', 'revision': 2},
                    {'op': 'rollback'}, {'op': 'diff'}]
        result = subprocess.check_output([args.binary, 'preview', args.neo, '--stream', '--rounds', '110',
                                          '--commit-output', dest], text=True, timeout=360,
                                         input=''.join(json.dumps(cmd)+'\n' for cmd in commands))
        (root/'neo-refined.jsonl').write_text(result)
        try:
            _, prior, stale, late, unchanged, refined, old, verified, exported, undo, restored = map(
                json.loads, result.splitlines())
        except ValueError as err:
            raise RuntimeError('invalid refinement response') from err
        require('stale' in stale['error'] and 'budget' in late['error'] and prior == unchanged,
                'failed refinement changed the preview')
        require(refined['ok'] and not refined['verified'] and refined['revision'] == 2 and
                refined['refined_islands'] > 0 and refined['geometry_id'] != preview['geometry_id'], refined)
        require('stale' in old['error'] and verified['verified'] and exported['verified'], (old, verified, exported))
        require(undo['revision'] == 3 and restored == {**prior, 'revision': 3}, 'rollback lost the repair')
        comparison = cli('diff', args.neo, dest, '--drc')
        require(not comparison['drc']['opens_after'] and not comparison['drc']['added'], comparison['drc'])
        require(set(comparison['changed_nets']) <= set(repair['movable_nets'] + [repair['net']]),
                'refinement touched an unrelated net')
        print('Neo6502: refined', refined['refined_islands'], 'islands in', refined['preview_seconds'], 's')

        # U2 has overlapping solid and thermal GND zones on both faces.
        repaired = root/'neo-planes.kicad_pcb'
        cli('--json', 'repair-planes', dest, '-o', repaired)
        checked = cli('diff', dest, repaired, '--drc')['drc']
        require(not checked['after']['by_type'].get('starved_thermal') and
                not checked['after']['unconnected_count'] and not checked['added'], checked)


if __name__ == '__main__':
    main()
