import argparse
import sys

import torch

from traininglib import args, trainingloop
from src.cells_yolo import train_yolo_on_cells, HARDCODED_DEFAULT_PATCHSIZE
from src.util import verify_reproducibility


def main(args:args.Namespace):
    if not args.allow_dirty:
        errors = verify_reproducibility(args)
        if errors:
            for err in errors:
                print(err)
            sys.exit(1)

    pretrained = args.pretrained
    if pretrained.lower() == 'none':
        pretrained = None
        if args.reuse_yolo is None:
            print('No pretrained model provided.')

    train_yolo_on_cells(
        splitfile         = args.trainsplit,
        px_per_mm         = args.px_per_mm,
        target_px_per_mm  = args.target_px_per_mm,
        inputsize         = args.inputsize,
        batchsize         = args.batchsize,
        epochs            = args.epochs,
        weightsfile       = pretrained,
        progress_callback = None,
        reuse_yolo        = args.reuse_yolo,
        reuse_maskhead    = args.reuse_maskhead,
        suffix            = args.suffix,
    )





def get_argparser() -> argparse.ArgumentParser:
    parser = args.base_training_argparser_with_splits(
        default_epochs    = 100,
        default_inputsize = HARDCODED_DEFAULT_PATCHSIZE,
        default_batchsize = 4,
        # default_lr=1e-4,
    )
    parser.add_argument(
        '--px-per-mm', 
        help     = 'Image resolution, single number or path to a file',
        required = True, 
    )
    parser.add_argument(
        '--target-px-per-mm',
        type     = float,
        help     = 'Input images will be resized to this resolution',
        required = False, 
    )
    parser.add_argument(
        '--reuse-yolo', 
        help = 'Path to previously trained yolo model. Will not train if provided.'
    )
    parser.add_argument(
        '--reuse-maskhead', 
        help = 'Path to previously trained mask head. Will not train if provided.'
    )
    parser.add_argument(
        '--pretrained', 
        required = True, # can be "none" but user must explicitly specify
        help     = 'Path to pretrained yolo model as starting point, or "none"'
    )
    parser.add_argument(
        '--allow-dirty',
        action = 'store_true',
        help   = 'Skip reproducibility checks',
    )
    return parser

if __name__ == '__main__':
    args = get_argparser().parse_args()
    main(args)
    print('done')
