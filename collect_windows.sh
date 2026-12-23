#!/usr/bin/env bash
# The data partition is selected by UUID; all software stays on Ubuntu.
set -euo pipefail
COLLECTION_WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 - "$COLLECTION_WORKSPACE" "$@" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

workspace = Path(sys.argv[1])
args = sys.argv[2:]
if not args:
    raise SystemExit('Usage: ./collect_windows.sh check | plan | run | status | stop [existing options]')
if any(a == '--root' or a.startswith('--root=') for a in args):
    raise SystemExit('This entry fixes --root to the verified Windows partition. Use collect.sh for other roots.')
device = Path('/dev/disk/by-uuid/30F4B581F4B54A3C')
if not device.exists():
    raise SystemExit('Windows data partition UUID 30F4B581F4B54A3C is unavailable; no data was written.')
device = device.resolve()
fs_type = subprocess.check_output(['lsblk', '-dn', '-o', 'FSTYPE', str(device)], text=True).strip()
if fs_type != 'ntfs':
    raise SystemExit('Expected the selected NTFS partition; refusing another filesystem.')

def mounted():
    result = subprocess.run(['findmnt', '--json', '--source', str(device), '--output', 'TARGET,OPTIONS'],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return json.loads(result.stdout)['filesystems'][0] if result.returncode == 0 else None

mount = mounted()
if mount is None:
    # Never use force, remove_hiberfile, ntfsfix, or automatic journal recovery.
    result = subprocess.run(['udisksctl', 'mount', '--block-device', str(device),
                             '--options', 'rw,norecover', '--no-user-interaction'],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        print(result.stdout + result.stderr, file=sys.stderr)
        raise SystemExit('Safe mount failed. Stop here: check Windows full shutdown / fast startup, or mount permissions. No forced recovery was attempted.')
    mount = mounted()
if not mount or 'rw' not in mount['options'].split(','):
    raise SystemExit('Partition is not mounted read/write. No collection was started.')
root = Path(mount['target']) / '第二篇小论文相关数据' / '采集数据'
if not (root / 'dataset_lock.json').is_file() or not os.access(str(root), os.W_OK):
    raise SystemExit('The migrated writable dataset was not found. Refusing to create a replacement dataset on Ubuntu.')
print('Windows dataset: %s (%s)' % (root, device), file=sys.stderr, flush=True)
os.chdir(str(workspace))
sys.path.insert(0, str(workspace))
if args[0] == 'check':
    if len(args) != 1:
        raise SystemExit('Usage: ./collect_windows.sh check')
    from data_collection.common import read
    from data_collection.plan import load
    from data_collection.runner import available_space, find_completed, provenance
    settings, formal, runs = load('formal')
    stored = read(root / 'dataset_lock.json')
    if provenance(settings, formal)['id'] != stored['id']:
        raise SystemExit('Frozen code/configuration changed: resume is blocked.')
    completed = [r['run_id'] for r in runs if find_completed(root, r, stored['id'])]
    remaining = [r for r in runs if r['run_id'] not in completed]
    disk_ok = True
    try:
        disk = available_space(root, settings, remaining)
    except RuntimeError as error:
        import shutil
        disk_ok = False
        disk = dict(free_gib=shutil.disk_usage(root).free / 1024**3,
                    budget_ok=False, reason=str(error))
    print(json.dumps(dict(dry_run=True, root=str(root), partition=str(device),
                          verified_completed=len(completed), remaining=len(remaining),
                          completed_run_ids=completed, disk=disk,
                          note='No ROS, simulation, recording or training started.'), indent=2))
    if not disk_ok:
        raise SystemExit(2)
else:
    os.execv(str(workspace / 'collect.sh'), [str(workspace / 'collect.sh')] + args + ['--root', str(root)])
PY
