"""Lazy command imports keep data tools independent of PyTorch and live ROS."""
import argparse


def main():
    parser = argparse.ArgumentParser(description='Velocity compensation development tools')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'record', 'online', 'replay'):
        p = commands.add_parser(name)
        p.add_argument('--workspace', default='.')
        p.add_argument('--config', required=True)
        if name == 'freeze':
            p.add_argument('--output', required=True)
        elif name in ('record', 'replay'):
            p.add_argument('--lock', required=True)
            p.add_argument('--metadata', required=True)
            p.add_argument('--output', required=True)
            if name == 'record':
                p.add_argument('--seconds', type=float, required=True)
            else:
                p.add_argument('--sensor-bag', required=True)
                p.add_argument('--port', type=int, default=11581)
                p.add_argument('--rate', type=float, default=.75)
        else:
            p.add_argument('--checkpoint', required=True)
            p.add_argument('--device', default='cpu')
            p.add_argument('--compensation-mode', choices=('raw', 'weak'), default='raw')
    p = commands.add_parser('export')
    p.add_argument('--recording', required=True); p.add_argument('--output', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--trajectory', required=True); p.add_argument('--output', required=True)
    p = commands.add_parser('split')
    p.add_argument('--root', required=True); p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--held-out-groups', nargs='*', default=[])
    p = commands.add_parser('train')
    p.add_argument('--split', required=True); p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p = commands.add_parser('evaluate')
    p.add_argument('--split', required=True); p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True); p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--max-gap', type=float, default=.3)
    p = commands.add_parser('direction-audit')
    p.add_argument('--split', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--baseline-evaluation', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--include-diagnostics', action='store_true')
    p = commands.add_parser('smoke')
    p.add_argument('--workspace', default='.')
    p.add_argument('--sensor-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--device', default='cpu')
    p.add_argument('--port', type=int, default=11581)
    p.add_argument('--resume', action='store_true', help='Reuse verified completed data; create a fresh training attempt')
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'freeze':
        from .data.recording import freeze
        freeze(args['workspace'], args['config'], args['output'])
    elif command == 'record':
        from .data.recording import record
        record(args['workspace'], args['config'], args['lock'], args['metadata'], args['output'], args['seconds'])
    elif command == 'export':
        from .data.prepare import export
        export(args['recording'], args['output'])
    elif command == 'replay':
        from .data.replay import replay
        replay(args['workspace'], args['config'], args['lock'], args['sensor_bag'], args['metadata'], args['output'], args['port'], args['rate'])
    elif command == 'prepare':
        from .data.prepare import prepare
        prepare(args['trajectory'], args['output'])
    elif command == 'split':
        from .data.split import split
        split(args['root'], args['output'], args['seed'], args['held_out_groups'])
    elif command == 'train':
        from .training.train import train
        train(args['split'], args['config'], args['output'])
    elif command == 'evaluate':
        from .evaluation.evaluate import evaluate
        evaluate(args['split'], args['checkpoint'], args['output'], args['batch_size'], args['device'], args['max_gap'])
    elif command == 'online':
        from .runtime.ros_node import run
        run(args['checkpoint'], args['config'], args['workspace'], args['device'], args['compensation_mode'])
    elif command == 'direction-audit':
        from .evaluation.direction_audit import run
        run(args['split'], args['checkpoint'], args['baseline_evaluation'], args['output'], args['device'], args['include_diagnostics'])
    elif command == 'smoke':
        from .smoke import run
        run(args['workspace'], args['sensor_root'], args['output'], args['epochs'], args['device'], args['port'], args['resume'])


if __name__ == '__main__':
    main()
