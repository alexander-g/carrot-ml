import io
import os
import shutil
import tempfile
import time
import typing as tp

import numpy as np
import onnx
import torch
import ultralytics
assert hasattr(ultralytics, 'YOLO'), 'Adjust PYTHONPATH to import ultralytics'

from traininglib import datalib

from .cells_yolo import extras_for_yolo
from .treeringmodel import Treerings_CARROT, TreeringsInference, TreeringsDataset
from .util import load_and_scale_image, construct_model_metadata, prepare_for_training



# assuming minimum 0.1mm tree ring width, this results in 25px, should be enough
HARDCODED_GOOD_RESOLUTION = 250   # px/mm

def resolution_to_scale(px_per_mm:float) -> float:
    return  HARDCODED_GOOD_RESOLUTION / px_per_mm

HARDCODED_DEFAULT_PATCHSIZE = 640   # px

YOLO26S_SEMANTIC_PRETRAINED_WEIGHTS_URL = \
    'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-sem-ade20k.pt'



class TreeringsYOLO_Module(torch.nn.Module):
    def __init__(self, yolo:ultralytics.YOLO, px_per_mm:float):
        super().__init__()
        self.yolomodel = yolo.model
        # NOTE: in list to avoid capture by torch.nn.Module
        self._yolo = [yolo]
        self.inputsize = yolo.model.args['imgsz']
        self.px_per_mm = px_per_mm
    
    def forward(self, x:torch.Tensor):
        assert x.ndim == 4
        B,C,H,W = x.shape
        assert H <= self.inputsize and W <= self.inputsize, [self.inputsize, x.shape]

        # pad to avoid misalignment errors
        x = datalib.pad_to_minimum_size(x, self.inputsize)

        output = self.yolomodel(x)
        output = torch.nn.functional.interpolate(output, x.shape[-2:], mode='bilinear')
        
        # remove the padding again
        output = output[..., :H, :W]
        return output[:, -1:]



def create_dataset_for_yolo(
    splitfile: str, 
    patchsize: int, 
    px_per_mm: float | str | dict[str, float], 
    outputdir: str,
    target_px_per_mm: float|None = None
) -> str:
    target_px_per_mm = target_px_per_mm or HARDCODED_GOOD_RESOLUTION
    dataset = TreeringsDataset.from_splitfile(
        splitfile, 
        patchsize        = patchsize, 
        px_per_mm        = px_per_mm,
        target_px_per_mm = target_px_per_mm,
        dilation         = 2,
        cachedir         = outputdir,
    )
    cachedir = os.path.realpath(dataset.cachedir)

    # make sure files have the same name
    old_an_dir = os.path.join(cachedir, 'targets')
    new_an_dir = os.path.join(cachedir, 'masks')
    os.makedirs(new_an_dir, exist_ok=True)
    for inf, anf in dataset.items:
        new_anf = os.path.join(new_an_dir, os.path.basename(inf))
        # and is an instancemap, replace with mask
        anf = os.path.join(old_an_dir, os.path.basename(anf))
        shutil.copy(anf, new_anf)

    # yolo wants the folder to be called "images"
    shutil.copytree(
        os.path.join(cachedir, 'in'), 
        os.path.join(cachedir, 'images/'),
        dirs_exist_ok = True,
    )

    dataset_yaml = dataset_yaml_template.format(rootpath=cachedir)
    dataset_yamlfile = os.path.join(cachedir, 'dataset.yaml')
    open(dataset_yamlfile, 'w').write(dataset_yaml)
    return dataset_yamlfile



dataset_yaml_template = '''
path:  {rootpath}
train: images
val:   images

masks_dir: masks # semantic mask directory

names:
  0: background
  1: treeringboundary

label_mapping:
  -1: ignore_label
  0: 0
  255: 1
'''




def train_yolo_on_treerings(
    dataset_yaml:      str, 
    epochs:            int, 
    inputsize:         int, 
    batchsize:         int                             = 4,
    weightsfile:       str|None                        = None,
    progress_callback: tp.Callable[[float], None]|None = None,
    verbose:           bool                            = False,
    outputdir:         str                             = 'checkpoints/',
    target_px_per_mm:  float|None                      = None,
    splitfile:         str | None                      = None,
    suffix:            str | None                      = None,
    do_not_backup_code:bool                            = False,
):
    assert outputdir is not None, 'outputdir currently required'
    outputdir = os.path.abspath(outputdir)
    os.makedirs(outputdir, exist_ok=True)

    if not verbose:
        ultralytics.utils.set_logging('ultralytics', verbose)
    
    target_px_per_mm = target_px_per_mm or HARDCODED_GOOD_RESOLUTION
    meta = construct_model_metadata(
        modeltype = 'carrot-treerings',
        dataset   = splitfile or dataset_yaml,
    )

    # this instance will be saved to file
    yolo        = create_new_yolo_sem_model(weightsfile)
    module      = TreeringsYOLO_Module(yolo, px_per_mm=target_px_per_mm).eval()
    carrotmodel = \
        TreeringsYOLO_CARROT(TreeringsInference(module, patchsize=inputsize))

    carrotmodel, paths = prepare_for_training(
        carrotmodel, 
        outputdir, 
        inputsize, 
        epochs, 
        suffix, 
        do_not_backup_code, 
        meta
    )

    # this instance will be used for training
    # after training it contains some junk that causes issues when saving
    # only the weights are transferred to the instance above
    yolo2 = create_new_yolo_sem_model(weightsfile)

    if progress_callback is not None:
        on_epoch_end = lambda trainer: progress_callback(trainer.epoch / epochs)
        yolo2.add_callback("on_train_epoch_end", on_epoch_end)

    if not verbose:
        yolo2.overrides['plots'] = False
    yolo2.overrides['val'] = False

    results = yolo2.train(
        data    = dataset_yaml, 
        epochs  = epochs, 
        imgsz   = inputsize, 
        amp     = False, 
        flipud  = 0.5, 
        fliplr  = 0.5, 
        degrees = 90, 
        workers = 0, 
        batch   = batchsize, 
        verbose = verbose,
        project = paths.checkpointdir,
        name    = 'yolo',
    )

    ok = carrotmodel.module.module._yolo[0].load_state_dict(yolo2.state_dict())
    print(ok)
    carrotmodel.eval()

    carrotmodel.metadata = meta
    carrotmodel.save(paths.modelpath)
    if paths.modelpath_tmp is not None:
        # None if not backing up code
        os.remove(paths.modelpath_tmp)
    return carrotmodel


def create_new_yolo_sem_model(
    weightsfile: tp.Optional[str] = None, 
    remove_aux:  bool = False,
) -> ultralytics.YOLO:
    # NOTE: do not use tempfile.TemporaryDirectory because it creates
    # random names and this changes the hash of the final model file
    tempdir = os.path.join(tempfile.gettempdir(), 'carrot-tmp-dir')
    model_yamlfile = os.path.join( tempdir, 'model.yaml' )
    try:
        os.makedirs(tempdir, exist_ok=True)
        model_yaml = modified_model_yaml
        if remove_aux:
            model_yaml = __remove_aux_from_model_yaml(model_yaml)
        open(model_yamlfile, 'w').write(model_yaml)
        model = ultralytics.YOLO(model_yamlfile)
    finally:
        shutil.rmtree(tempdir)
    
    if weightsfile is not None:
        model.load(weightsfile)
    return model


model_yaml = '''
# Ultralytics  AGPL-3.0 License - https://ultralytics.com/license

# Ultralytics YOLO26 semantic segmentation model with P3/8 and P4/16 head inputs
# Model docs: https://docs.ultralytics.com/models/yolo26
# Task docs: https://docs.ultralytics.com/tasks/semantic

# Parameters
nc: 19 # number of classes (Cityscapes default)
scales: # model compound scaling constants, i.e. 'model=yolo26n-sem.yaml' will call yolo26-sem.yaml with scale 'n'
  # [depth, width, max_channels]
#   n: [0.50, 0.25, 1024] # summary: 260 layers, 2,572,280 parameters, 2,572,280 gradients, 6.1 GFLOPs
  s: [0.50, 0.50, 1024] # summary: 260 layers, 10,009,784 parameters, 10,009,784 gradients, 22.8 GFLOPs
#   m: [0.50, 1.00, 512] # summary: 280 layers, 21,896,248 parameters, 21,896,248 gradients, 75.4 GFLOPs
#   l: [1.00, 1.00, 512] # summary: 392 layers, 26,299,704 parameters, 26,299,704 gradients, 93.8 GFLOPs
#   x: [1.00, 1.50, 512] # summary: 392 layers, 58,993,368 parameters, 58,993,368 gradients, 209.5 GFLOPs

# YOLO26n backbone
backbone:
  # [from, repeats, module, args]
  - [-1, 1, Conv, [64, 3, 2]] # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]] # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]] # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]] # 5-P4/16
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]] # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5, 3, True]] # 9
  - [-1, 2, C2PSA, [1024]] # 10

# YOLO26n semantic segmentation head
head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]] # cat backbone P4
  - [-1, 2, C3k2, [512, True]] # 13

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]] # cat backbone P3
  - [-1, 2, C3k2, [256, True]] # 16 (P3/8-small)

  - [[16, 13], 1, SemanticSegment, [nc]] # SemanticSegment
'''



modified_model_yaml = '''
nc: 2
scales: # model compound scaling constants, i.e. 'model=yolo26n-sem.yaml' will call yolo26-sem.yaml with scale 'n'
  # [depth, width, max_channels]
#   n: [0.50, 0.25, 1024] # summary: 260 layers, 2,572,280 parameters, 2,572,280 gradients, 6.1 GFLOPs
  s: [0.50, 0.50, 1024] # summary: 260 layers, 10,009,784 parameters, 10,009,784 gradients, 22.8 GFLOPs
#   m: [0.50, 1.00, 512] # summary: 280 layers, 21,896,248 parameters, 21,896,248 gradients, 75.4 GFLOPs
#   l: [1.00, 1.00, 512] # summary: 392 layers, 26,299,704 parameters, 26,299,704 gradients, 93.8 GFLOPs
#   x: [1.00, 1.50, 512] # summary: 392 layers, 58,993,368 parameters, 58,993,368 gradients, 209.5 GFLOPs

# YOLO26n backbone
backbone:
  # [from, repeats, module, args]
  - [-1, 1, Conv, [64, 3, 2]] # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]] # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]] # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]] # 5-P4/16
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]] # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5, 3, True]] # 9
  - [-1, 2, C2PSA, [1024]] # 10

# YOLO26n semantic segmentation head
head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]] # cat backbone P4
  - [-1, 2, C3k2, [512, True]] # 13

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]] # cat backbone P3
  - [-1, 2, C3k2, [256, True]] # 16 (P3/8-small)

  # extra block for higher resolution
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  # concatenate with layer 2 for details
  - [[-1, 2], 1, Concat, [1]]
  - [-1, 2, C3k2, [128, True]] # 19 (P2/4)

    # NOTE2SELF: SemanticSegment uses only the first 2 inputs
  - [[-1, 13], 1, SemanticSegment, [nc]] # SemanticSegment
'''


def __remove_aux_from_model_yaml(yaml:str) -> str:
    lines = yaml.strip().split('\n')
    last_line = lines[-1]
    assert 'SemanticSegment' in last_line
    assert '-1' in last_line
    last_line = '  - [[-1], 1, SemanticSegment, [nc]]'
    lines[-1] = last_line

    return '\n'.join(lines)



class TreeringsYOLO_CARROT(Treerings_CARROT):
    # override
    def extra_exports(self, pe:torch.package.PackageExporter):
        return extras_for_yolo(pe, getattr(self, 'metadata', None))



class TreeringsYOLO_ONNXWrapper(torch.nn.Module):
    def __init__(self, m:TreeringsYOLO_Module):
        super().__init__()
        self.m = m
    
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4
        assert x.shape[-1] == 3
        assert x.dtype == torch.uint8
        x = x.permute(0,3,1,2).float() / 255
        x = self.m(x)
        # future-proofing in case I change something
        assert x.shape[1] == 1, x.shape
        x = x[:,0]
        return x


def export_treerings_yolo_to_onnx(
    module:     TreeringsInference, 
    outputpath: str,
    inputsize:  int = HARDCODED_DEFAULT_PATCHSIZE,
    metadata:   dict[str, str] | None = None,
):
    px_per_mm = module.module.px_per_mm
    wrapper   = TreeringsYOLO_ONNXWrapper(module.module)

    inputs = (torch.zeros([1,inputsize,inputsize,3], dtype=torch.uint8), )
    buffer = io.BytesIO()

    torch.onnx.export(
        model         = wrapper,
        args          = inputs,
        f             = buffer,       # type: ignore[arg-type]
        export_params = True,
        training      = torch.onnx.TrainingMode.EVAL,
        input_names   = ['x'],
        output_names  = ['y'],
        verbose       = False,
        dynamo        = False,
        do_constant_folding = False
        #opset_version = 12,
    )
    buffer.seek(0)
    onnxbytes = bytes(buffer.getbuffer())
    # open(outputpath, 'wb').write(onnxbytes)

    onnx_model = onnx.load_model_from_string(onnxbytes)
    # onnx_model = onnx.load(outputpath)
    meta = (
        dict(metadata)
        if metadata is not None
        else construct_model_metadata('carrot-treerings')
    ) | {
        "px-per-mm": f"{px_per_mm}",
        "modeltype": "carrot-treerings",
    }
    for key, value in meta.items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = str(value)

    onnx.save(onnx_model, outputpath)






def start_training_from_carrot(
    filepairs:         tp.List[tp.Tuple[str,str]],
    cachedir:          str,
    px_per_mm:         float,
    epochs:            tp.Optional[int],
    steps:             tp.Optional[int] = None,
    progress_callback: tp.Optional[tp.Callable[[float], None]] = None,
    weightsfile:       tp.Optional[str] = None,
    _min_epochs:       int = 25,
) -> Treerings_CARROT:
    batchsize = 4
    assert (epochs is None) != (steps is None)
    if epochs is None:
        epochs = int( np.ceil(steps / (len(filepairs) / batchsize)) )
        epochs = max(epochs, _min_epochs)
    
    splitfile = os.path.join(cachedir, 'dataset.yaml')
    datalib.save_file_tuples(splitfile, filepairs)
    patchsize = HARDCODED_DEFAULT_PATCHSIZE
    dataset_yaml = create_dataset_for_yolo(
        splitfile, 
        patchsize, 
        px_per_mm, 
        outputdir = cachedir
    )

    carrotmodel = train_yolo_on_treerings(
        dataset_yaml, 
        epochs, 
        inputsize          = patchsize, 
        weightsfile        = weightsfile, 
        progress_callback  = progress_callback,
        verbose            = False,
        outputdir          = cachedir,
        splitfile          = splitfile,
        do_not_backup_code = True
    )
    return carrotmodel





