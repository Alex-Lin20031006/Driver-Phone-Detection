"""Explicit command entry points: importing the package never starts training."""
import argparse
import json
from .detection import detect
from .training import train, resume, evaluate, load_config


def parser():
    """Keep CLI defaults at None where a JSON profile may supply the value."""
    p = argparse.ArgumentParser(description='Driver phone-use detection capstone')
    commands = p.add_subparsers(dest='command', required=True)
    run = commands.add_parser('detect', help='Process recorded video')
    for key in ('weights', 'source', 'output'):
        run.add_argument('--' + key, required=True)
    run.add_argument('--conf', type=float, default=0.7)
    run.add_argument('--iou', type=float, default=0.7, help='NMS overlap threshold')
    run.add_argument('--imgsz', type=int, default=640)
    run.add_argument('--device', default='cpu')
    run.add_argument('--show', action='store_true')
    run.add_argument('--no-video', action='store_true')
    run.add_argument('--event-class', help='Exact label for optional scene-level events')
    run.add_argument('--event-seconds', type=float, default=1.0)
    tr = commands.add_parser('train', help='Start a new training experiment')
    tr.add_argument('--data', required=True)
    tr.add_argument('--config', help='JSON training profile')
    for key in ('model', 'device', 'project', 'name', 'optimizer'):
        tr.add_argument('--' + key, default=None)
    for key in ('epochs', 'batch', 'imgsz', 'patience', 'seed', 'workers', 'close_mosaic'):
        tr.add_argument('--' + key.replace('_', '-'), type=int, default=None)
    for key in ('lr0', 'weight_decay'):
        tr.add_argument('--' + key.replace('_', '-'), type=float, default=None)
    for key in ('cache', 'deterministic'):
        tr.add_argument('--' + key, action=argparse.BooleanOptionalAction, default=None)
    rs = commands.add_parser('resume', help='Resume interrupted last.pt')
    rs.add_argument('--weights', required=True)
    rs.add_argument('--device', default='cpu')
    ev = commands.add_parser('evaluate', help='Evaluate a labeled val/test split')
    for key in ('weights', 'data', 'output'):
        ev.add_argument('--' + key, required=True)
    ev.add_argument('--split', choices=('val', 'test'), default='test')
    ev.add_argument('--device', default='cpu')
    ev.add_argument('--imgsz', type=int, default=640)
    ev.add_argument('--batch', type=int, default=4)
    plot = commands.add_parser('plot', help='Plot training and validation losses')
    plot.add_argument('--csv', required=True)
    plot.add_argument('--output', default='outputs/loss.png')
    gui = commands.add_parser('gui', help='Desktop video selection, progress and cancellation')
    gui.add_argument('--device', default='cpu')
    return p


def main():
    """Keep user-facing errors concise while leaving the Python API testable."""
    p = parser()
    args = vars(p.parse_args())
    command = args.pop('command')
    try:
        if command == 'detect':
            args['save_video'] = not args.pop('no_video')
            print(json.dumps(detect(**args), indent=2))
        elif command == 'train':
            data, profile = args.pop('data'), args.pop('config')
            print(train(data, load_config(profile, **args)))
        elif command == 'resume':
            print(resume(**args))
        elif command == 'evaluate':
            print(evaluate(**args))
        elif command == 'plot':
            from .plotting import plot_loss
            plot_loss(args['csv'], args['output'])
        else:
            from .gui import launch
            launch(args['device'])
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        p.exit(1, f'Error: {exc}\n')
    except KeyboardInterrupt:
        p.exit(130, 'Interrupted; partial artifacts may remain. Choose a new output directory.\n')


if __name__ == '__main__':
    main()
