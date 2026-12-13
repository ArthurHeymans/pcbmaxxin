"""Compare a KiCad demo microstrip cross section with a separate atlc executable."""
import argparse
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from check import HERE, read_report, stage


def bitmap(dest, section, scale):
    # Odd-mode symmetry: solve only the positive leg against a vertical
    # grounded wall at half the specified edge gap. Double its impedance.
    stack = section['stack']
    h = round(stack['height_mm'] * scale)
    t = round(stack['thickness_mm'] * scale)
    w = round(section['width_mm'] * scale)
    gap = section['gap_mm']
    left = round(gap * scale / 2) if gap else 8*h
    width = (left + w + 8*h + 3) // 4 * 4
    height = 1 + h + t + 8*h
    air, substrate = bytes.fromhex('ffffff'), bytes.fromhex('563412')
    ground, signal = bytes.fromhex('00ff00'), bytes.fromhex('0000ff')
    ground_row = ground * width
    air_row = ground + air * (width - 2) + ground
    trace_row = ground + air * (left - 1) + signal * w + air * (width - left - w - 1) + ground
    board_row = ground + substrate * (width - 2) + ground
    data = ground_row + board_row*h + trace_row*t + air_row*(height - h - t - 2) + ground_row
    header = struct.pack('<2sIHHIIiiHHIIiiII', b'BM', 54+len(data), 0, 0, 54, 40, width,
                         height, 1, 24, 0, len(data), 0, 0, 0, 0)
    dest.write_bytes(header+data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=HERE.parent/'target/release/pcbmaxxin')
    parser.add_argument('--atlc', default='atlc')
    parser.add_argument('--demo-root', type=Path, required=True)
    parser.add_argument('--scale', type=int, default=400, choices=range(200, 801), metavar='PIXELS_PER_MM')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        name = 'CM5_MINIMA_3.kicad_pcb'
        src, = args.demo_root.glob(f'*/{name}')
        board = Path(tmp)/name
        stage(name, src, board)
        for width, gap in ((0.13, None), (0.13, 0.20), (0.48, None), (0.90, 0.90)):
            cmd = [args.binary, 'cross-section', board, '--layer', 'F.Cu', '--width-mm', str(width)]
            if gap:
                cmd += ['--gap-mm', str(gap)]
            result = board.with_suffix('.json')
            with result.open('w') as stream:
                subprocess.run(cmd, check=True, stdout=stream, timeout=30)
            section = read_report(result)
            bmp = board.with_suffix('.bmp')
            bitmap(bmp, section, args.scale)
            er = section['stack']['epsilon_r']
            output = subprocess.check_output([args.atlc, '-s', '-S', '-c', '0.00001', '-d', f'123456={er}', bmp],
                                             text=True, timeout=120)
            match = re.search(r'Zo=\s*([0-9.]+) Ohms', output)
            if not match:
                raise RuntimeError(f'No atlc impedance: {output}')
            reference = float(match[1]) * (2 if gap else 1)
            estimate = section['estimate']['ohm']
            relative = abs(estimate - reference) / reference
            print(f'width={width}, gap={gap}: {estimate:.3f} ohm, atlc {reference:.3f} ohm, difference {relative:.2%}')
            if not relative < 0.03:
                raise RuntimeError('more than 3% disagreement with atlc')


if __name__ == '__main__':
    main()
