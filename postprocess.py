import argparse
import glob
import json
import os
import shutil
import sys

import PIL.Image

sys.path.insert(0,'cpp/build/')
import carrot_postprocessing_ext as postp




def get_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--splitfile', help='Path to .txt split file')
    group.add_argument('--treerings', help='Path to .treerings.png')

    parser.add_argument('--cells', help='Path to .cells.png')
    parser.add_argument(
        '--output', 
        required = True, 
        help     = 'Where to save the output. Will copy masks'
    )
    return parser


def main(args: argparse.Namespace):
    treeringfiles:list[str]
    cellfiles:list[str]|None

    if args.splitfile is not None:
        treeringfiles, cellfiles = load_splitfile(args.splitfile)
    else:
        treeringfiles, cellfiles = \
            collect_files_from_paths(args.treerings, args.cells)
    
    os.makedirs(args.output, exist_ok=True)

    for i, treeringfile in enumerate(treeringfiles):
        imsize  = PIL.Image.open(treeringfile).size
        imshape = imsize[::-1]

        cellfile = cellfiles[i] if cellfiles is not None else None
        if cellfile is not None:
            assert imsize == PIL.Image.open(cellfile).size
        
        output   = postp.postprocess_combined(
            cellfile, 
            treeringfile, 
            workshape = imshape, 
            og_shape  = imshape
        )

        basename = os.path.basename(treeringfile).removesuffix('.treerings.png')

        ring_points: list[tuple] = output['ring_points_xy']
        ring_points_path = \
            os.path.join(args.output, basename) + '.ring_points.json'
        
        with open(ring_points_path, 'w') as f:
            json.dump([ (a.tolist(), b.tolist()) for a,b in ring_points ], f, indent=2)

        treeringspath = os.path.join(args.output, basename) + '.treerings.png'
        shutil.copy(treeringfile, treeringspath)
        
        if cellfile is not None:
            cellpath = os.path.join(args.output, basename) + '.cells.png'
            shutil.copy(cellfile, cellpath)
        
        if 'ringmap_workshape_png' in output:
            ringmappath = os.path.join(args.output, basename) + '.ringmap.png'
            open(ringmappath, 'wb').write( output['ringmap_workshape_png'] )
        
        if 'cell_info' in output:
            cell_info_path = os.path.join(args.output, basename) + '.cell_info.json'
            json.dump(output['cell_info'], open(cell_info_path, 'w'))


def collect_files_from_paths(
    treeringspath: str, 
    cellspath:     str|None,
) -> tuple[list[str], list[str]|None]:
    treeringfiles = sorted( 
        glob.glob( os.path.join(treeringspath, '*.treerings.png') ) 
    )

    cellfiles: list[str]|None = None
    if cellspath is not None:
        cellfiles = sorted( 
            glob.glob( os.path.join(cellspath, '*.cells.png') ) 
        )
        assert len(cellfiles) == len(treeringfiles), \
            [len(cellfiles), len(treeringfiles)]

        for f0, f1 in zip(cellfiles, treeringfiles):
            assert os.path.basename(f0).split('.')[0] \
                == os.path.basename(f1).split('.')[0]
    return treeringfiles, cellfiles


def load_splitfile(filepath:str) -> tuple[list[str], list[str]]:
    with open(filepath) as f:
        lines = f.read().strip().split('\n')

    basedir = os.path.realpath( os.path.dirname(filepath) )
    
    treeringfiles = []
    cellfiles     = []
    for line in lines:
        _inputpath, treeringpath, cellpath = line.split(',')
        treeringpath = treeringpath.strip()
        cellpath     = cellpath.strip()

        if not os.path.isabs(treeringpath):
            treeringpath = os.path.join(basedir, treeringpath)
        if not os.path.isabs(cellpath):
            cellpath = os.path.join(basedir, cellpath)

        treeringfiles.append(treeringpath)
        cellfiles.append(cellpath)
    return treeringfiles, cellfiles


if __name__ == '__main__':
    args = get_argparser().parse_args()
    main(args)

    print('done')