"""Exercise bounded signal repair on a copy of the ECC83 output from check_agent."""
import collections
import json
import re
import shutil
import subprocess

from check import drc
from check_plan import require


def check_repair(binary, solved):
    # Split the long B.Cu track in the verified demo. Bring an adjacent net
    # into the gap with a detour, leaving its boundary-crossing lead fixed.
    source = solved.with_name('gap.kicad_pcb')
    text = solved.read_text()
    # The routing pitch can shift the endpoints. Split only the vertical
    # target span that crosses the entire gap inside this repair window.
    spans = re.finditer(r'^\t\(segment \(start (145\.\d+) ([\d.]+)\) \(end \1 ([\d.]+)\) '
                        r'\(width 0\.3\) \(layer "B.Cu"\) \(net "P4\\\\P1"\)\)$', text, re.M)
    span, = [m for m in spans if float(m[2]) > 127 and float(m[3]) < 123]
    track = span[0]
    text = text.replace(track, track.replace(span[3], '127.0')+'\n'+track.replace(span[2], '123.0'))
    old, = re.findall(r'\(segment\s+\(start 149.86 111.125\)\s+\(end 149.86 124.841\).*?\n\t\)', text, re.S)
    neighbor = 'Net-(P4-PM)'
    points = [(149.86, 111.125), (149.86, 123.85), (145.32, 123.85), (145.32, 124.841), (149.86, 124.841)]
    detour = [f'(segment (start {x} {y}) (end {u} {v}) (width 0.2) (layer "B.Cu") (net "{neighbor}"))'
              for (x, y), (u, v) in zip(points[:-1], points[1:], strict=True)]
    text = text.replace(old, '\n\t'.join(detour))
    source.write_text(text)
    shutil.copyfile(solved.with_suffix('.kicad_pro'), source.with_suffix('.kicad_pro'))
    # Round-trip the fault through KiCad so retained and removed segments
    # have normal UUIDs and the native record ordering. Start unfilled.
    subprocess.run(['kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board',
                    '-o', source.with_suffix('.rpt'), source], check=True, timeout=180)
    text = re.sub(r'\n\t\t\(filled_polygon\s+.*?\n\t\t\)', '', source.read_text(), flags=re.S)
    text = text.replace('\n\t\t(fill yes\n', '\n\t\t(fill\n')
    require('(filled_polygon' not in text and '\n\t\t(fill yes' not in text, 'input should be unfilled')
    source.write_text(text)
    before, baseline = drc(source)
    require(before['unconnected'] == 1, 'fixture should have one open')
    rect = [145, 122.75, 150.2, 127.25]
    target = r'P4\P1'
    repair = {'op': 'repair', 'net': target, 'region_mm': rect, 'movable_nets': [neighbor],
              'preserve_outside': True, 'budget_ms': 2000}

    def run(src, name, commands):
        dest = src.with_name(name+'.kicad_pcb')
        proc = subprocess.run([binary, 'preview', src, '--stream', '--commit-output', dest],
                              input=''.join(json.dumps(c)+'\n' for c in commands), text=True,
                              capture_output=True, timeout=90, check=True)
        dest.with_suffix('.jsonl').write_text(proc.stdout)
        try:
            return dest, [json.loads(s) for s in proc.stdout.splitlines()]
        except ValueError as error:
            raise RuntimeError('invalid repair response') from error

    explore = {'op': 'explore', 'net': target, 'region_mm': rect, 'max_movable_nets': 1,
               'candidates': 4, 'budget_ms': 3000}
    scratch, probes = run(source, 'explore', [dict(explore, allowed_nets=[]),
                                            dict(explore, max_movable_nets=0), explore,
                                            {'op': 'diff'}, {'op': 'commit', 'revision': 0},
                                            dict(explore, region_mm=[141, 118.75, 154.2, 131.25],
                                                 allowed_nets=[neighbor])])
    require(not scratch.exists() and not probes[4]['ok'] and not probes[3]['changed_nets'], probes)
    require(all(p['revision'] == 0 and not p['verified'] for p in probes), probes)
    require(all(p['ok'] and not p['candidates'] for p in probes[:2]), probes)
    # The larger box allows either a fixed-copper detour or displacing
    # the neighbor. The fixed route must rank first even though it is longer.
    ranked = probes[5]['candidates']
    require(len(ranked) >= 2 and len({c['geometry_id'] for c in ranked}) == len(ranked), probes[5])
    require(not ranked[0]['request']['movable_nets'] and ranked[0]['diff']['removed'] == 0 and
            any(c['diff']['removed'] > 0 for c in ranked[1:]), ranked)
    require(probes[2]['candidates'], 'missing ECC83 repair')
    option = probes[2]['candidates'][0]
    require(option['request']['movable_nets'] == [neighbor], option)
    commands = [dict(repair, movable_nets=[]), dict(repair, preserve_outside=False),
                dict(repair, region_mm=[145, 123.1, 150, 126]), dict(repair, budget_ms=1),
                option['request'], {'op': 'diff'}, repair, {'op': 'rollback'}, {'op': 'diff'}, repair,
                {'op': 'commit', 'revision': 1}, {'op': 'commit', 'revision': 3},
                {'remaining': 'keep', 'tasks': [{'route': {'kind': 'signal', 'net': target}}]},
                {'op': 'diff'}, explore, dict(explore, budget_ms=1), option['request'], {'op': 'diff'}]
    dest, replies = run(source, 'fixed', commands)
    require(all(not r['ok'] and r['revision'] == 0 for r in replies[:4]), replies[:4])
    require('budget' in replies[3]['error'], 'missing deadline rejection')
    trial = replies[4]
    require(trial['ok'] and not trial['verified'] and trial['missing_after'] == 0, trial)
    require(trial['geometry_id'] == option['geometry_id'] and trial['diff'] == option['diff'],
            'exploration and repair disagree')
    require(not replies[14]['ok'] and 'no explicit target gap' in replies[14]['error'], replies[14])
    require(not replies[15]['ok'] or replies[15]['timed_out'], replies[15])
    require(not replies[16]['ok'] and 'stale' in replies[16]['error'], 'accepted stale repair')
    require(replies[17] == replies[13], 'exploration changed a prior preview')
    require(not replies[6]['ok'] and replies[6]['revision'] == 1, 'repaired an already closed branch')
    require(replies[7]['revision'] == 2 and not replies[8]['changed_nets'], 'rollback lost original')
    require(not replies[10]['ok'] and replies[11]['verified'], 'revision guard failed')
    require(set(replies[5]['changed_nets']) == {target, neighbor}, 'changed an unrelated net')
    require(not replies[12]['ok'] and replies[13]['revision'] == 3 and
            replies[13]['changed_nets'] == replies[5]['changed_nets'], 'apply silently discarded repair')
    raw = dest.read_text()
    require('\n\t\t(fill yes' in raw and '(filled_polygon' in raw, 'committed zone is unfilled')
    after, _ = drc(dest, baseline)
    require(not after['unconnected'] and not after['new_errors'], after)
    # The published polygon must follow the repair, not the old detour.
    refilled = dest.with_name('refilled.kicad_pcb')
    shutil.copyfile(dest, refilled)
    shutil.copyfile(dest.with_suffix('.kicad_pro'), refilled.with_suffix('.kicad_pro'))
    subprocess.run(['kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board',
                    '-o', refilled.with_suffix('.rpt'), refilled], check=True, timeout=180)
    def fills(path):
        return re.findall(r'\(filled_polygon\s+.*?\n\t\t\)', path.read_text(), re.S)
    require(fills(source) != fills(dest) == fills(refilled), 'published stale zone fill')
    # Compare complete original records, including UUIDs and the lead which
    # starts outside but ends inside the edit rectangle. Only three may go.
    def records(s):
        return collections.Counter(re.findall(r'^\t\((?:segment|via|arc)\b(?: [^\n]*|\n.*?^\t\))', s, re.M | re.S))
    a, b = records(text), records(dest.read_text())
    def normalized(item):
        return ' '.join(re.sub(r'\s*\(uuid "[^"]*"\)\s*', '', item).split())
    removed = {normalized(item): item for item in (a-b).elements()}
    require(sum((a-b).values()) == 3 and set(removed) == set(detour[1:]), 'outside copper changed')
    for item in b-a:
        require(item.startswith('\t(segment '), 'unexpected via or arc')
        width, = re.findall(r'\(width ([\d.]+)\)', item)
        radius = float(width)/2
        for x, y in re.findall(r'\((?:start|end) ([\d.]+) ([\d.]+)\)', item):
            require(rect[0]+radius <= float(x) <= rect[2]-radius and
                    rect[1]+radius <= float(y) <= rect[3]-radius, 'new copper outside region')
    locked = source.with_name('locked.kicad_pcb')
    block = removed[detour[1]]
    locked.write_text(text.replace(block, block[:-1]+' (locked yes))'))
    shutil.copyfile(source.with_suffix('.kicad_pro'), locked.with_suffix('.kicad_pro'))
    rejected, r = run(locked, 'refused', [repair, {'op': 'commit', 'revision': 1}])
    require(not any(x['ok'] for x in r) and not rejected.exists(), 'locked track moved')
    print('regional repair:', trial['attempts'], trial['preview_seconds'], flush=True)
