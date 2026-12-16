import os
import typing as tp


import numpy as np
import scipy
import torch
import torchvision

from traininglib import datalib, modellib
from traininglib.segmentation import grid_for_patches
from traininglib import trainingloop
from .cell_utils import delineate_instancemap, CellsDataset
from .util import load_and_scale_image, resize_tensor



# assuming 10-250um cell sizes, this results in 10-250px
HARDCODED_GOOD_RESOLUTION = 1000   # px/mm

HARDCODED_MIN_CELLSIZE_UM = 10
HARDCODED_MIN_CELLSIZE_PX = \
    HARDCODED_MIN_CELLSIZE_UM * 1000 // HARDCODED_GOOD_RESOLUTION



HARDCODED_DEFAULT_PATCHSIZE = 800












# TODO: remove
# basic mask rcnn
class MaskRCNN_CellsModule(torch.nn.Module):
    def __init__(self, inputsize:int, **kw):
        super().__init__()
        self.basemodule = torchvision.models.detection.maskrcnn_resnet50_fpn(
            pretrained = True, 
            progress   = False,
            box_detections_per_img = 250,
            box_nms_thresh = 0.30,
        )
        self.basemodule.transform.min_size = (inputsize,)
        self.basemodule.roi_heads.score_thresh = 0.5

        self.inputsize = inputsize
        self.px_per_mm = HARDCODED_GOOD_RESOLUTION

    def forward(self, *x):
        outputs = self.basemodule(*x)
        if self.training:
            return outputs
        for output in outputs:
            instancemaps = masks_to_instancemap(output['masks'])
            output['instances'] = instancemaps
            del output['masks']
        return outputs


RawBatch = tp.List[ tp.Tuple[torch.Tensor, torch.Tensor] ]

class MaskRCNN_TrainStep(modellib.SaveableModule):
    def __init__(self, module:MaskRCNN_CellsModule, inputsize:int):
        super().__init__()
        self.module    = module
        self.inputsize = inputsize
        self._device_indicator = torch.nn.Parameter(torch.empty(0))

    def forward(self, raw_batch:RawBatch):
        x,t = prepare_batch(
            raw_batch,
            augment   = True,
            patchsize = self.inputsize,
            device    = self._device_indicator.device,
            whiteout_prob = 0.025,
        )
        lossdict = self.module(x, t)
        loss = torch.stack( [*lossdict.values()] ).sum()
        logs = {k:v.item()  for k,v in lossdict.items()}
        return loss, logs


jitter = torchvision.transforms.ColorJitter(
    brightness = (0.7, 1.3),
    contrast   = (0.7, 1.3),
    saturation = (0.7, 1.3),
    hue        = (-0.15, 0.15)
)

def prepare_batch(
    raw_batch: RawBatch, 
    augment:   bool, 
    patchsize: int,
    device:    torch.device,
    whiteout_prob: float = 0.0,
):
    all_inputs  = []
    all_targets = []

    for i, item in enumerate(raw_batch):
        x = torch.as_tensor(item[0])
        t = torch.as_tensor(item[1])

        # augmentation: fully white or black image
        if torch.rand(1) < whiteout_prob:
            x = x * 0 # all black
            t = t * 0 # no target
            if torch.rand(1) < 0.5:
                x = x + 1 # all white

        if augment:
            x, t = datalib.random_crop(
                x[None], 
                t[None],
                patchsize=patchsize, 
                modes=['bilinear', 'nearest']
            )
            x, t = datalib.random_rotate_flip(x, t)

        instancemap = t[0,0]
        # DONT: instancemap = exclude_border_instances(instancemap)

        masks  = instancemap_to_masks(instancemap)
        boxes  = masks_to_boxes(masks)
        labels = torch.ones(len(boxes), dtype=torch.int64)

        all_inputs.append(x[0])
        all_targets.append({
            'boxes':  boxes.to(device),
            'masks':  masks.to(device),
            'labels': labels.to(device),
        })

    inputs = torch.stack(all_inputs).to(device)
    if augment:
        # NOTE: jitter should be done on gpu, slow otherwise
        inputs = jitter(inputs)
    return inputs, all_targets


def instancemap_to_masks(instancemap:torch.Tensor) -> torch.Tensor:
    assert instancemap.ndim == 2
    assert instancemap.dtype == torch.int64
    # relabel to contiguous 0..N
    _, instancemap = torch.unique(instancemap, return_inverse=True)

    masks = torch.nn.functional.one_hot(instancemap).permute(2,0,1)[1:].bool()
    return masks

def masks_to_boxes(masks:torch.Tensor) -> torch.Tensor:
    assert masks.ndim == 3   # CHW
    assert masks.dtype == torch.bool

    all_boxes:tp.List[torch.Tensor] = []
    for i in range(len(masks)):
        coordinates_yx = torch.argwhere( masks[i] )
        coordinates_xy = torch.flip(coordinates_yx, dims=[-1])
        p0 = coordinates_xy.min(0).values
        p1 = coordinates_xy.max(0).values +1
        box = torch.cat([p0,p1])
        all_boxes.append(box)
    
    if len(all_boxes) == 0:
        return torch.empty([0,4])
    return torch.stack(all_boxes).float()


def exclude_border_instances(instancemap:torch.Tensor) -> torch.Tensor:
    assert instancemap.ndim == 2 and instancemap.dtype == torch.int64
    
    instancemap = instancemap.clone()

    row0 = instancemap[0]
    row1 = instancemap[-1]
    col0 = instancemap[:, 0]
    col1 = instancemap[:,-1]
    for i in torch.unique( torch.cat([row0, row1, col0, col1]) ):
        instancemap[instancemap == i] = 0
    return instancemap


@torch.jit.script_if_tracing
def masks_to_instancemap(
    masks:           torch.Tensor, 
    threshold:       float = 0.5,
    remove_overlaps: bool = False,
    split_overlaps:  bool = False,
    largest_only:    bool = False,
) -> torch.Tensor:
    '''Convert masks as returned by Mask-RCNN (shape [N,1,H,W]) to a [H,W]
       int32 instancemap, with each instance having a unique value'''
    assert masks.ndim == 4 and masks.shape[1] == 1
    # NOTE: need .shape[0] instead of len() for onnx
    n = masks.shape[0]
    if n == 0:
        return torch.zeros(masks.shape[2:], device=masks.device, dtype=torch.int32)
    masks = masks[:,0]
    masks = (masks > threshold)
    if not torch.jit.is_scripting() and largest_only:
        masks = keep_largest_object(masks)
    if split_overlaps:
        masks = split_overlapping_masks(masks)
    if remove_overlaps:
        overlaps = torch.sum(masks, dim=0, keepdim=True) > 1
        masks    = masks * ~overlaps
    
    # byte() seems slightly faster
    instances = masks.byte().argmax(0) + masks.any(0)
    instances = instances.to(torch.int32)
    return instances

@torch.jit.script_if_tracing
def split_overlapping_masks(masks:torch.Tensor) -> torch.Tensor:
    '''Given individual masks (shape [N,H,W]) split areas overlapped by 2 masks
       into two, with pixels assigned to the closest mask.
       Will remove areas overlapped by 3 or more masks. '''
    assert masks.ndim == 3
    assert masks.dtype == torch.bool

    if masks.shape[0] < 2:
        return masks

    # NOTE: converting to float makes this faster, but need to check for onnx
    counts = masks.float().sum(dim=0)
    triple_overlaps = (counts >= 3)
    double_overlaps = (counts == 2)

    # removing 3-overlaps, for simplicity
    masks = masks * ~triple_overlaps[None]

    # only 2-overlaps left
    overlaps = double_overlaps  # [H,W]
    if not overlaps.any():
        return masks

    # overlap pixel coordinates
    indices  = torch.nonzero(overlaps) # [M,2]
    
    # N-channel pixels
    overlap_pixels = masks[:, indices[:,0], indices[:,1]] # [N,M]
    # must have exactly 2 positive values per pixel
    mask_index_per_pixel = torch.topk(overlap_pixels.float(), k=2, dim=0).indices # [2,M]
    
    # a unique integer for each overlap, assuming we have less than 2^32 pixels
    overlap_labels = (
        mask_index_per_pixel[0] * masks.shape[0] + mask_index_per_pixel[1]
    )
    # optional, relabel to range [0,G)
    overlap_labels = torch.unique(overlap_labels, return_inverse=True)[1] # [M]

    # center of only the masks participating in overlaps
    active_masks, inverse_indices = \
        torch.unique(mask_index_per_pixel, return_inverse=True)
    active_centroids = mask_centroids(masks[active_masks]) # [K,2]

    # distances from mask center to corresponding overlap pixels
    distances = torch.linalg.vector_norm(
        active_centroids[inverse_indices.reshape(2, -1), :] # [2,M,2]
        - torch.stack([indices, indices], dim=0),           # [2,M,2]
        dim = -1
    ) # [2,M]

    # for each overlap and corresponding mask, find the pixel closest to the mask
    overlap_start0 = indices[groupwise_argmin(distances[0], overlap_labels)] # [G,2]
    overlap_start1 = indices[groupwise_argmin(distances[1], overlap_labels)] # [G,2]

    # compute the distance for each overlap pixel to this point
    n_pixels_per_overlap = torch.unique(overlap_labels, return_counts=True)[1] # [G]
    distances0 = torch.linalg.vector_norm(
        overlap_start0[overlap_labels] - indices.float(),
        dim = -1,
    )
    distances1 = torch.linalg.vector_norm(
        overlap_start1[overlap_labels] - indices.float(),
        dim = -1,
    )

    # for each overlap pixel, decide which mask to use
    mask_per_pixel = mask_index_per_pixel[
        torch.stack([distances0, distances1], dim=0).argmin(0),
        torch.arange( mask_index_per_pixel.shape[1], device=masks.device )
    ] # [M]


    #output = masks.clone()
    output = masks # no clone, already copied above
    output[:, indices[:,0], indices[:,1]] = 0
    output[mask_per_pixel, indices[:,0], indices[:,1]] = 1

    return output


@torch.jit.script_if_tracing
def groupwise_argmin(x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    assert labels.shape == x.shape
    assert labels.dtype == torch.int64

    if labels.shape[0] == 0:
        return torch.empty([0], dtype=torch.int64, device=x.device)

    # assuming every group is represented at least once
    n = x.shape[0]
    G = int(labels.max() + 1)
    groups  = torch.arange(G, device=labels.device, dtype=labels.dtype)
    matches = labels[None] == groups[:,None]  # [G, N]
    masked  = torch.where(matches, x[None], torch.inf)
    return masked.argmin(dim=1)  # [G], indices into x (int64)

def mask_centroids(masks:torch.Tensor) -> torch.Tensor:
    '''Compute the centroids of individual masks (shape[N,H,W]). 
       Return value of shape [N,2], float32, y first x second. '''
    assert masks.ndim == 3
    assert masks.dtype == torch.bool

    h, w = masks.shape[1:]
    ys = torch.arange(h, device=masks.device, dtype=torch.float32)
    xs = torch.arange(w, device=masks.device, dtype=torch.float32)

    masks_f32 = masks.to(torch.float32)
    counts = masks_f32.sum(dim=(1, 2)).clamp(min=1)

    cy = (masks_f32.sum(dim=2) * ys).sum(dim=1) / counts
    cx = (masks_f32.sum(dim=1) * xs).sum(dim=1) / counts

    return torch.stack((cy, cx), dim=1)



def keep_largest_object(masks:torch.Tensor) -> torch.Tensor:
    assert masks.ndim == 3
    assert masks.dtype == torch.bool

    kernel = np.ones([3,3], dtype=np.int32)
    output:tp.List[torch.Tensor] = []
    for m in masks:
        m = m.detach().cpu()
        labeled, n = scipy.ndimage.label(m.numpy(), kernel)
        if n > 1:
            uniques, counts = np.unique(labeled, return_counts=True)
            # zero is background
            largest_object_label = uniques[1:][counts[1:].argmax()]
            m = torch.as_tensor(labeled == largest_object_label)
        output.append(m)
    return torch.stack(output).to(masks.device)


class InstanceDataset(CellsDataset):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)

        self.items = self._postprocess_annotations()
    
    def _postprocess_annotations(self):
        '''Perform connected components on annotations'''
        new_cachefile = os.path.join(self.cachedir, 'cachefile2.csv')
        if os.path.exists(new_cachefile):
            return datalib.load_file_pairs(new_cachefile)

        outputdir = os.path.join(self.cachedir, 'labeled')
        new_items = []
        for inf, anf in self.items:
            an = datalib.load_image(anf, mode='L').bool().numpy()
            instancemap, _ = scipy.ndimage.label(an[0], structure=np.ones([3,3]))
            instancemap_t = torch.as_tensor(instancemap)
            
            outputpath = os.path.join(outputdir, os.path.basename(anf))
            datalib.write_image_tensor(outputpath, instancemap_t)

            new_items.append( (inf, outputpath) )
        
        datalib.save_file_tuples(new_cachefile, new_items)
        return new_items
    
    def __getitem__(self, i:int):
        inputfile, targetfile = self.items[i]
        input  = datalib.load_image(inputfile)
        target = datalib.load_image(targetfile, mode='L', normalize=False).long()
        return input, target
    
    # NOTE: override for a more recent traininglib change
    def collate_fn(self, raw_batch:RawBatch) -> RawBatch:
        return raw_batch


class MaskRCNN_Cells_CARROT(modellib.SaveableModule):
    def __init__(self, module:MaskRCNN_CellsModule):
        super().__init__()
        self.module = module
        self.requires_grad_(False).eval()

        self.patchsize = self.module.inputsize
        self.slack = 128                                                        # TODO
        self._device_indicator = torch.nn.Parameter(torch.empty(0))
    
    def process_image(
        self, 
        imagepath: str, 
        px_per_mm: float,
        batchsize: int = 1,
        outputshape: tp.Optional[tp.Tuple[int,int]] = None,
        progress_callback: tp.Optional[tp.Callable[[float],None]] = None
    ):
        assert outputshape is None or len(outputshape) == 2

        # NOTE: scaling down already here for more memory efficient image loading
        scale = self.module.px_per_mm / px_per_mm
        if scale < 1.0:
            x, og_shape = load_and_scale_image(imagepath, scale)
            # image already scaled down, px_per_mm is now same as module's
            px_per_mm = self.module.px_per_mm
        else:
            # working resolution is larger than the image resolution
            # load normally, scale down in the module
            x, og_shape = load_and_scale_image(imagepath, 1.0)

        grid, slack, n = self.prepare_grid(x, px_per_mm)
        instancemap_patches = []
        for i in range(0, n, batchsize):
            instancemaps = self.process_batch(x, px_per_mm, grid, i, batchsize)
            instancemap_patches.extend(instancemaps)

            if progress_callback is not None:
                progress_callback( i/n )
        stitched = stitch_and_relabel_instancemaps_from_grid(
            instancemap_patches, 
            grid, 
            slack
        )
        if outputshape is None:
            outputshape = og_shape
        
        current_shape = stitched.shape
        output_is_smaller = \
            (outputshape[0] < current_shape[0]) or (outputshape[1] < current_shape[1])
        
        # NOTE: delineate the smaller image
        # delineating before downsampling might reverse delineation
        # delineating og-sized images can result in oom
        if not output_is_smaller:
            stitched = delineate_instancemap(stitched)

        stitched = datalib.resize_tensor2(
            # classmap[None].float(), 
            stitched[None].float(),
            outputshape, 
            'nearest'
        )[0].to(stitched.dtype)

        if output_is_smaller:
            stitched = delineate_instancemap(stitched)
        full_output = (stitched > 0)
        
        return full_output.cpu().numpy()

    
    def prepare_grid(self, x:torch.Tensor, px_per_mm:float):
        assert x.ndim == 3 and x.shape[-1] == 3 and x.dtype==torch.uint8, \
            'Input must be a single RGB uint8 image in HWC format'
        
        # original size
        H,W = x.shape[:2]
        
        # training resolution vs input resolution ratio
        scale = self.module.px_per_mm / px_per_mm

        patchsize = int(self.patchsize / scale)
        slack     = max(int(self.slack / scale +1), 8)

        shape = torch.tensor([H, W])
        grid  = grid_for_patches(shape, patchsize, slack).long()
        n     = grid.reshape(-1,4).shape[0]
        
        return grid, slack, n
    

    def prepare_batch(self, x_list:tp.List[torch.Tensor]) -> torch.Tensor:
        x = torch.stack(x_list)

        assert x.ndim == 4
        assert x.dtype == torch.uint8
        assert x.shape[-1] == 3

        device = self._device_indicator.device
        x = x.to(device)
        x = x.permute(0,3,1,2) / 255

        return x
    
    def process_batch(
        self, 
        x:         torch.Tensor, 
        px_per_mm: float,
        grid:      torch.Tensor, 
        i:         int, 
        batchsize: int
    ) -> tp.List[torch.Tensor]:
        n = grid.reshape(-1,4).shape[0]

        x_patches = []
        for j in range(i, min(i+batchsize, n)):
            gridcell = grid.reshape(-1,4)[j]
            x_patch  = get_patch_from_grid(x, grid, torch.tensor(j))
            x_patches.append(x_patch)

        x_batch = self.prepare_batch(x_patches)
        output:torch.Tensor = self.module(x_batch, px_per_mm=px_per_mm)
        instancemaps = [item['instances'] for item in output]
        return instancemaps



@torch.jit.script_if_tracing
def get_patch_from_grid(
    x:    torch.Tensor, 
    grid: torch.Tensor, 
    i:    torch.Tensor
) -> torch.Tensor:
    # assuming HWC
    assert x.ndim == 3
    assert x.shape[-1] == 3

    patch = grid.reshape(-1, 4)[i].long()
    return x[patch[0]:patch[2], patch[1]:patch[3], :]



def IoU_matrix(a:torch.Tensor, b:torch.Tensor, zero_out_zero:bool) -> torch.Tensor:
    assert a.ndim == b.ndim == 2
    assert a.shape == b.shape
    assert a.dtype == b.dtype == torch.int32  # 32 bits required because of .view()
    assert a.device == b.device

    # ensure labels are sequential
    a = torch.unique(a, return_inverse=True)[1].to(torch.int32)
    b = torch.unique(b, return_inverse=True)[1].to(torch.int32)

    uniques_a, counts_a = torch.unique(a, return_counts=True)
    uniques_b, counts_b = torch.unique(b, return_counts=True)
    matrix = torch.empty(
        [len(uniques_a), len(uniques_b)], 
        dtype  = torch.int64, 
        device = a.device,
    )

    # stack and view as int64 for faster processing
    stacked = torch.stack([a,b], dim=-1).view(torch.int64)
    uniques_ab, counts_ab = torch.unique(stacked, return_counts=True)

    # back to int32 and labels that overlap are paired [N,2]
    unstacked = uniques_ab.view(torch.int32).reshape(-1,2)

    intersections_mat = torch.zeros_like(matrix)
    intersections_mat[unstacked[:,0], unstacked[:,1]] = counts_ab

    unions_mat =  torch.zeros_like(matrix)
    unions_mat += counts_a[:,None]
    unions_mat += counts_b[None,:]
    unions_mat = unions_mat - intersections_mat

    iou_mat = intersections_mat / unions_mat
    iou_mat[unions_mat == 0] = 0

    if zero_out_zero:
        iou_mat[uniques_a == 0, :] = 0
        iou_mat[:, uniques_b == 0] = 0

    return iou_mat



# y0,x0,y1,x1
Box_YXYX = tp.Tuple[int,int,int,int]
# x0,y0,x1,y1
Box_XYXY = tp.Tuple[int,int,int,int]
# y,x,h,w
Box_YXHW = tp.Tuple[int,int,int,int]

def relabel_instancemaps(
    map0:        torch.Tensor, 
    map1:        torch.Tensor,
    overlapbox0: Box_YXYX,
    overlapbox1: Box_YXYX,
    next_value:  int,
    minimum_iou: float = 0.1,
) -> torch.Tensor:
    '''Relabel instance map `map1` so that overlapping instances have the same 
       value as in map0. (overlap boxes in format left,top,width,height) '''
    assert map0.ndim == map1.ndim == 2
    assert map0.dtype in [torch.int64, torch.int32]
    assert map0.dtype == map1.dtype 
    assert overlapbox0[2:] == overlapbox1[2:]
    assert (torch.tensor(overlapbox0) >= 0).all()
    assert (torch.tensor(overlapbox1) >= 0).all()

    x0,y0,w0,h0 = overlapbox0
    x1,y1,w1,h1 = overlapbox1
    overlap0 = map0[y0:, x0:][:h0,:w0]
    overlap1 = map1[y1:, x1:][:h1,:w1]
    assert overlap0.shape == overlap1.shape, [overlap0.shape, overlap1.shape]

    iou = IoU_matrix(overlap0, overlap1, zero_out_zero=True)
    good_iou_indices = torch.argwhere(iou > minimum_iou)
    overlap_uniques = torch.stack([
        torch.unique(overlap0)[good_iou_indices[:,0]],
        torch.unique(overlap1)[good_iou_indices[:,1]]
    ], dim=-1)
    
    # TODO: this is a simplification, rework this properly
    adjacency_labels = \
        torch.cat( [overlap_uniques[:,:1], overlap_uniques[:,:1]], dim=-1 )
    relabeled_map1 = relabel(map1, overlap_uniques[:,1], overlap_uniques[:,0])
    #unchanged_in_map1 = (map1 == relabeled_map1)  # wrong!
    unchanged_in_map1 = ~torch.isin(map1, overlap_uniques[:,1])
    relabeled_map1 = torch.where( 
        (map1 > 0) & unchanged_in_map1, 
        relabeled_map1 + next_value + 1, 
        relabeled_map1 
    )
    return relabeled_map1

def relabel(
    instancemap: torch.Tensor,
    from_labels: torch.Tensor,
    to_labels:   torch.Tensor,
) -> torch.Tensor:
    assert instancemap.ndim == 2 and instancemap.dtype in [torch.int64, torch.int32]
    assert from_labels.ndim == 1 and from_labels.dtype in [torch.int64, torch.int32]
    assert to_labels.ndim == 1   and to_labels.dtype in [torch.int64, torch.int32]

    n = int(instancemap.max())
    new_labels = torch.arange(n+1, dtype=instancemap.dtype, device=instancemap.device)
    new_labels[from_labels] = to_labels
    new_instancemap = new_labels[instancemap]
    return new_instancemap




def stitch_and_relabel_instancemaps_from_grid(
    instancemaps: tp.List[torch.Tensor], 
    grid:         torch.Tensor,
    slack:        int,
) -> torch.Tensor:
    assert grid.ndim == 3 and grid.shape[-1] == 4
    assert grid.dtype == torch.int64
    grid = torch.as_tensor(grid) # because
    H,W  = grid.shape[:2]
    assert H * W == len(instancemaps)

    grid_rows:tp.List[torch.Tensor] = []
    instancemap_rows:tp.List[torch.Tensor] = []
    next_value = 1
    for i in range(H):
        for j in range(1, W):
            gridcell0 = grid[i,j-1]
            gridcell1 = grid[i,j]
            overlap   = compute_overlap(gridcell0, gridcell1) # type: ignore
            y0,x0,h,w = overlap
            overlap0  = (x0 - gridcell0[1], y0 - gridcell0[0], w, h)
            overlap1  = (x0 - gridcell1[1], y0 - gridcell1[0], w, h)
            instancemap0 = instancemaps[i*W + j-1]
            instancemap1 = instancemaps[i*W + j]
            next_value = max(next_value, instancemap0.max() + 1)
            instancemap1 = \
                relabel_instancemaps(instancemap0, instancemap1, overlap0, overlap1, next_value)
            instancemap0, instancemap1 = \
                union_instancemaps_at_overlap(
                    instancemap0, 
                    instancemap1, 
                    tuple(gridcell0), 
                    tuple(gridcell1)
                )
            instancemaps[i*W + j-1] = instancemap0
            instancemaps[i*W + j]   = instancemap1
        
        gridcell_row_i = torch.cat([grid[i,0,:2], grid[i,-1,2:]], dim=-1)
        row_shape = tuple(grid[0,-1,2:])
        instancemap_row_i = \
            datalib.stitch_overlapping_patches(instancemaps[i*W:][:W], row_shape, slack)
        # NOTE: setting previous maps to None to conserve memory
        for _q in range(i*W, (i+1)*W):
            instancemaps[_q] = None  # type: ignore

        next_value = 1
        if i > 0:
            gridcell0 = grid_rows[i-1]
            gridcell1 = gridcell_row_i
            overlap   = compute_overlap(gridcell0, gridcell1) # type: ignore
            y0,x0,h,w = overlap
            overlap0  = (x0 - gridcell0[1], y0 - gridcell0[0], w, h)
            overlap1  = (x0 - gridcell1[1], y0 - gridcell1[0], w, h)
            instancemap_row_i = relabel_instancemaps(
                instancemap_rows[i-1],
                instancemap_row_i,
                overlap0,
                overlap1,
                next_value,
            )
            instancemap_rows[i-1], instancemap_row_i = \
                union_instancemaps_at_overlap(
                    instancemap_rows[i-1],
                    instancemap_row_i,
                    tuple(gridcell0),
                    tuple(gridcell1),
                )
        instancemap_rows.append(instancemap_row_i)
        grid_rows.append(gridcell_row_i)

    for i in range(H):
        instancemap_row_i = instancemap_rows[i]
        if i > 0:
            rowslack = (grid[i-1,0,2] - grid[i,0,0]) // 2
            instancemap_row_i = instancemap_row_i[rowslack:]
        if i+1 < H:
            rowslack = (grid[i,0,2] - grid[i+1,0,0]) // 2
            instancemap_row_i = instancemap_row_i[:-rowslack]
        instancemap_rows[i] = instancemap_row_i
    instancemap = torch.cat(instancemap_rows, dim=0)
    return instancemap




def compute_overlap(
    box0: Box_YXYX, 
    box1: Box_YXYX,
) -> Box_YXHW:
    y0_0, x0_0, y1_0, x1_0 = box0
    y0_1, x0_1, y1_1, x1_1 = box1

    intersect_x0 = max(x0_0, x0_1)
    intersect_y0 = max(y0_0, y0_1)
    intersect_x1 = min(x1_0, x1_1)
    intersect_y1 = min(y1_0, y1_1)

    overlap_width  = max(0, intersect_x1 - intersect_x0)
    overlap_height = max(0, intersect_y1 - intersect_y0)

    overlap_box = (intersect_y0, intersect_x0, overlap_height, overlap_width)
    return overlap_box

def union_instancemaps_at_overlap(
    instancemap0: torch.Tensor,
    instancemap1: torch.Tensor,
    gridcell0:    Box_YXYX,
    gridcell1:    Box_YXYX
) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    '''Combine two instancemaps, using non-zero pixels of either map.
       Inputs are modified. '''
    assert instancemap0.ndim == 2
    

    # overlap in absolute coordinates
    overlap   = compute_overlap(gridcell0, gridcell1)
    y0,x0,h,w = overlap
    # overlaps within the two instancemaps
    overlap0  = (x0 - gridcell0[1], y0 - gridcell0[0], w, h)
    overlap1  = (x0 - gridcell1[1], y0 - gridcell1[0], w, h)

    crop0 = instancemap0[overlap0[1]:, overlap0[0]:][:h, :w]
    crop1 = instancemap1[overlap1[1]:, overlap1[0]:][:h, :w]

    union = torch.stack([crop0, crop1]).max(0).values
    instancemap0[overlap0[1]:, overlap0[0]:][:h, :w] = union
    instancemap1[overlap1[1]:, overlap1[0]:][:h, :w] = union

    return instancemap0, instancemap1



def start_training_from_carrot(
    filepairs: tp.List[tp.Tuple[str,str]],
    cachedir:  str,
    px_per_mm: float,
    epochs:    tp.Optional[int],
    steps:     tp.Optional[int] = None,
    progress_callback: tp.Optional[tp.Callable[[float], None]] = None,
    finetunemodule: tp.Optional[MaskRCNN_CellsModule] = None,
) -> MaskRCNN_Cells_CARROT:
    patchsize = HARDCODED_DEFAULT_PATCHSIZE

    module = MaskRCNN_CellsModule(patchsize)
    if finetunemodule is not None:
        print( module.load_state_dict(finetunemodule.state_dict()) )
    
    trainstep = MaskRCNN_TrainStep(module, inputsize=patchsize)
    # NOTE: *2 because of cropping augmentations
    dataset = InstanceDataset(
        filepairs, 
        patchsize = patchsize*2, 
        px_per_mm = px_per_mm,
        cachedir  = cachedir,
    )

    ld:tp.Sequence = datalib.create_dataloader( # type: ignore
        dataset, 
        batch_size = 8,
        shuffle    = True,
        loader_type = 'threaded',
    )
    trainingloop.train(trainstep, ld, epochs=epochs, steps=steps, progress_callback=progress_callback, lr=1e-4)

    carrotmodel = MaskRCNN_Cells_CARROT(trainstep.module)
    return carrotmodel



