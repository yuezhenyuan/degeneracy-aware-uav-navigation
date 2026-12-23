"""Independent collection entry. Plan/status never import or initialize ROS."""
import argparse
import json
from pathlib import Path
from .common import read, write
from .plan import describe, load


def main():
    parser = argparse.ArgumentParser(description='Fixed-plan unattended localization data collection')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('plan', help='Dry-run: validate fixed files and print tasks/coverage, no process launch')
    p.add_argument('--batch', choices=('pilot', 'formal'), default='pilot')
    p.add_argument('--root', default='runs/collection_v1')
    p.add_argument('--report', help='Optional NEW JSON dry-run report path')
    p.add_argument('--all', action='store_true', help='Print each task and its planned parameters')
    p = commands.add_parser('run')
    p.add_argument('--batch', choices=('pilot', 'formal'), required=True)
    p.add_argument('--root', default='runs/collection_v1')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--visualize', action='store_true')
    p.add_argument('--min-free-gib',type=float,help='Explicit operational reserve override; never changes trajectory/noise')
    p.add_argument('--disk-rate-mib-s',type=float,help='Explicit storage-estimate override; logged separately from fixed plan')
    for name in ('status', 'stop'):
        p = commands.add_parser(name)
        p.add_argument('--root', default='runs/collection_v1')
    p = commands.add_parser('make-split', help='Use the fixed assignment AFTER export/prepare; never randomly split windows')
    p.add_argument('--root', default='runs/collection_v1')
    p.add_argument('--batch', choices=('pilot', 'formal'), required=True)
    p.add_argument('--prepared-root', required=True)
    p.add_argument('--output', required=True)
    a = parser.parse_args()
    if a.command == 'plan':
        report = describe(a.batch, a.root)
        if a.report:
            if Path(a.report).exists():
                raise FileExistsError('Dry-run report already exists')
            write(a.report, report)
        concise = {k: v for k, v in report.items() if k != 'tasks'}
        print(json.dumps(concise, indent=2, ensure_ascii=False))
        if a.all:
            for task in report['tasks']:
                print(json.dumps(task, ensure_ascii=False))
        print('DRY RUN ONLY: no ROS, simulation, recording or training was started.')
    elif a.command == 'run':
        from .runner import run_batch
        run_batch(a.batch, a.root, a.resume, a.visualize, a.min_free_gib, a.disk_rate_mib_s)
    elif a.command == 'status':
        root = Path(a.root)
        if not (root / 'dataset_lock.json').exists():
            print('No dataset initialized. View plan first; no collection has been started.')
            return
        # Lightweight status only; expensive artifact validation is done on resume.
        records = []
        for attempt in sorted(root.glob('runs/*/attempt_*/result.json')):
            result = read(attempt)
            records.append(dict(run_id=attempt.parents[1].name, attempt=attempt.parent.name,
                                status=result['status'], training_eligible=result.get('training_eligible', False)))
        active = read(root / 'active_runner.json') if (root / 'active_runner.json').exists() else {}
        from .processes import same_process
        active['alive'] = same_process(active) if active.get('pid') else False
        current = read(root / 'current.json') if (root / 'current.json').exists() else {}
        print(json.dumps(dict(active=active, current=current, attempts=records,
                             summary=read(root / 'progress.json') if (root / 'progress.json').exists() else {},
                             note='Status does not validate hashes; run --resume validates before skipping.'), indent=2, ensure_ascii=False))
    elif a.command == 'stop':
        from .runner import stop
        stop(a.root)
    elif a.command == 'make-split':
        from .runner import make_split
        make_split(a.root, a.prepared_root, a.output, a.batch)


if __name__ == '__main__':
    main()
