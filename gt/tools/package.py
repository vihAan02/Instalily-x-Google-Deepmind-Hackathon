"""Build submission.zip from submission/<system>/ folders (system folders at zip root).

  python tools/package.py                       # all systems in submission/
  python tools/package.py power_grid traffic -o uploads/v1.zip
"""
import argparse
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / 'submission'   # overridden by --root
sys.path.insert(0, str(ROOT / 'tools'))
from specs import SYSTEMS  # noqa: E402

SKIP_NAMES = {'.DS_Store', '__pycache__'}
SKIP_SUFFIX = {'.pyc', '.log'}
MAX_ZIP, MAX_EXPANDED = 30 * 2**20, 300 * 2**20


def secrets():
    vals = [os.environ.get(k) for k in ('GROUNDTRUTH_KEY', 'GEMMA_API_KEY', 'GOOGLE_API_KEY')]
    return [v.encode() for v in vals if v and len(v) >= 8]


def package(systems, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    keys = secrets()
    expanded = 0
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as zf:
        for system in systems:
            folder = SUB / system
            if not (folder / 'predict.py').exists():
                raise SystemExit(f'{system}: missing predict.py')
            for path in sorted(folder.rglob('*')):
                if path.is_dir() or path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIX \
                        or any(part in SKIP_NAMES for part in path.parts):
                    continue
                data = path.read_bytes()
                if any(k in data for k in keys):
                    raise SystemExit(f'refusing: credential found in {path}')
                expanded += len(data)
                zf.writestr(str(path.relative_to(SUB)), data)
    size = output.stat().st_size
    if size > MAX_ZIP or expanded > MAX_EXPANDED:
        raise SystemExit(f'too large: zip {size} B, expanded {expanded} B')
    with zipfile.ZipFile(output) as zf:
        names = zf.namelist()
    print(f'wrote {output} ({size/1024:.1f} KiB zipped, {expanded/1024:.1f} KiB expanded)')
    for n in names:
        print('  ', n)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('systems', nargs='*')
    parser.add_argument('-o', '--output', type=Path, default=ROOT / 'uploads' / 'submission.zip')
    parser.add_argument('--root', default=None, help='folder holding <system>/ subfolders (default submission/)')
    args = parser.parse_args()
    if args.root:
        SUB = Path(args.root).resolve()
    systems = args.systems or [s for s in SYSTEMS if (SUB / s).is_dir()]
    package(systems, args.output)
