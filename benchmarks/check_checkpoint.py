"""Exercise Ocean checkpoint reuse and cold fallback with real KiCad refills."""
import argparse
import collections
import shutil
import subprocess
import tempfile
from pathlib import Path

from check import HERE, drc, read_report, stage


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=HERE.parent/'target/release/pcbmaxxin')
    parser.add_argument('--demo-root', type=Path, required=True)
    parser.add_argument('--boards', type=Path, help='Also exercise translation on the pinned Olimex ESP32-S3')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.output or Path(tempfile.mkdtemp(prefix='pmx-'))
    print(root, flush=True)

    def prepare(src, name):
        folder = root/name
        folder.mkdir(parents=True, exist_ok=False)
        board = folder/'input.kicad_pcb'
        for ext in ['.kicad_pcb', '.kicad_pro']:
            stage(src.stem+ext, src.with_suffix(ext), board.with_suffix(ext))
        return board

    def run(board, label, expected, *flags, rounds=8):
        out = board.with_name(label+'.kicad_pcb')
        pitch = [] if '--pitch' in flags else ['--pitch', '0.25']
        proc = subprocess.run([args.binary, '--json', 'ocean', board, '-o', out,
                               '--rounds', str(rounds), *pitch, *flags],
                              capture_output=True, text=True, timeout=1200)
        out.with_suffix('.log').write_text(proc.stderr)
        require(proc.returncode == 0, f'{label}: {proc.stderr[-500:]}')
        summary = out.with_suffix('.summary.json')
        summary.write_text(proc.stdout)
        data = read_report(summary)
        mode = data['checkpoint']
        print(label, mode, round(data['summary']['total_ms']/1000, 3), flush=True)
        require(mode == expected or isinstance(mode, dict) and expected in mode, label)
        require(not data['drc']['unconnected_count'], f'{label}: unexpected open')
        return out

    demo, = args.demo_root.glob('*/ecc83-pp.kicad_pcb')
    board = prepare(demo, 'demo')
    cache = board.with_suffix('.pmx')
    cold = run(board, 'cold', 'cold', '--checkpoint', cache)
    saved = cache.read_bytes()
    exact = run(board, 'exact', 'exact', '--resume', cache)
    require(cold.read_bytes() == exact.read_bytes(), 'exact replay changed copper')
    broken = cache.with_name('broken.pmx')
    broken.write_bytes(saved[:-1])
    run(board, 'corrupt', 'fallback', '--resume', broken)
    run(board, 'rounds', 'fallback', '--resume', cache, rounds=9)
    run(board, 'pitch', 'fallback', '--resume', cache, '--pitch', '0.40')
    shifted = board.with_name('shifted.kicad_pcb')
    text = board.read_text()
    require(text.count('(at 141.605 99.695 90)') == 1, 'unexpected C1 placement')
    shifted.write_text(text.replace('(at 141.605 99.695 90)', '(at 141.705 99.695 90)'))
    shutil.copyfile(board.with_suffix('.kicad_pro'), shifted.with_suffix('.kicad_pro'))
    run(shifted, 'through-hole', 'fallback', '--resume', cache)
    with board.with_suffix('.kicad_pro').open('a') as f:
        f.write('\n')
    run(board, 'project', 'fallback', '--resume', cache)
    proc = subprocess.run([args.binary, 'ocean', board, '--checkpoint', cache, '-o',
                           board.with_name('overwrite.kicad_pcb')], capture_output=True, timeout=10)
    require(proc.returncode and cache.read_bytes() == saved, 'overwrote a checkpoint')
    if not args.boards:
        return

    board = prepare(args.boards/'ESP32-S3-DevKit-LiPo_Rev_B.kicad_pcb', 'passive')
    subprocess.run(['kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board',
                    '-o', board.with_suffix('.rpt'), board], check=True, timeout=180)
    cache = board.with_suffix('.pmx')
    cold = run(board, 'original', 'cold', '--checkpoint', cache, rounds=400)
    text = board.read_text()
    location = '(at 134.747 95.631)'
    moved = '(at 135.347 95.631)'
    require(text.count(location) == 1, 'R2 placement changed in demo')
    edit = board.with_name('edit.kicad_pcb')
    edit.write_text(text.replace(location, moved))
    shutil.copyfile(board.with_suffix('.kicad_pro'), edit.with_suffix('.kicad_pro'))
    updated = edit.with_suffix('.pmx')
    patched = run(edit, 'patched', 'translated', '--resume', cache, '--checkpoint', updated, rounds=400)
    require(moved in patched.read_text(), 'lost placement edit')
    def copper(p):
        return collections.Counter(s for s in p.read_text().splitlines() if s.startswith(('\t(segment ', '\t(via ')))
    require(sum((copper(cold)-copper(patched)).values()) == 1, 'unexpected copper displacement')
    report, _ = drc(patched, drc(cold)[1])
    require(not report['unconnected'] and not report['new_errors'], 'independent refill rejected patch')
    again = run(edit, 'again', 'exact', '--resume', updated, rounds=400)
    require(again.read_bytes() == patched.read_bytes(), 'lost patched copper')


if __name__ == '__main__':
    main()
