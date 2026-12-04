"""Evaluate a PeriContext checkpoint using the bundled BasicTS runner."""

from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--cfg', required=True, help='matching training configuration')
    parser.add_argument('--ckpt', required=True, help='existing model checkpoint (.pt)')
    parser.add_argument('-g', '--gpus', default='0', help='visible GPU IDs')
    parser.add_argument('--device', choices=('gpu', 'cpu'), default='gpu')
    args = parser.parse_args()
    if not Path(args.cfg).is_file():
        parser.error(f'Configuration not found: {args.cfg}')
    if not Path(args.ckpt).is_file():
        parser.error(f'Checkpoint not found: {args.ckpt}')

    import basicts

    basicts.launch_evaluation(
        cfg=args.cfg,
        ckpt_path=args.ckpt,
        device_type=args.device,
        gpus=args.gpus,
    )


if __name__ == '__main__':
    main()
