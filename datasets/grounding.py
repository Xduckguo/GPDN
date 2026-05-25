# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.

import math
import random

import clip
import nncore
import torch
import torchvision.transforms as T
from nncore.dataset import DATASETS, Dataset
from nncore.ops import temporal_iou
from nncore.parallel import DataContainer
import io
import os
import zipfile

import einops
import numpy as np

from .eval.auxiliary_postprocessing import *

from .eval import vtg_eval

_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)

import hashlib


def _unwrap_blob_label(label):
    x = label
    while x is not None and type(x).__name__ == 'DataContainer' and hasattr(x, 'data'):
        x = x.data
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            raise ValueError('blob label: empty sequence')
        x = x[0]
        while x is not None and type(x).__name__ == 'DataContainer' and hasattr(x, 'data'):
            x = x.data
    if not isinstance(x, dict):
        raise TypeError(
            f'blob label: expected a dict annotation after unwrap, got {type(x)!r}'
        )
    return x


def _open_npz_from_disk(path):

    with open(path, 'rb') as f:
        blob = f.read()
    return np.load(io.BytesIO(blob), allow_pickle=True)


@DATASETS.register()
class Grounding(Dataset):

    _DEFAULT_PQ_LG = 231    # 3 * 77
    _DEFAULT_PQ_DIM = 768   # CLIP ViT-L/14

    def __init__(self,
                 label_path,
                 video_path=None,
                 cache_path=None,
                 query_path=None,
                 pseudo_query_dir=None,
                 use_cache=False,
                 min_video_len=-1,
                 max_video_len=-1,
                 max_saliency=12,
                 fps=None,
                 unit=None):
        assert fps is not None
        self.pipeline = T.Compose([T.Normalize(_MEAN, _STD)])

        self.label_path = label_path
        self.video_path = video_path
        self.cache_path = cache_path
        self.query_path = query_path
        self.pseudo_query_dir = pseudo_query_dir
        self.use_cache = use_cache
        self.min_video_len = min_video_len
        self.max_video_len = max_video_len
        self.max_saliency = max_saliency
        self.fps = fps
        self.unit = unit
        
        label = nncore.load(label_path)
        self.label = []
        for anno in label:
            if min_video_len > 0 and float(anno['duration']) < min_video_len:
                continue
            if max_video_len > 0 and float(anno['duration']) > max_video_len:
                continue
            if 'tacos' in label_path:
                anno['vid'] = f"{anno['vid']}-cam-002"
            self.label.append(anno)


        # Option 2: Take all the potential qids of the query_path
        #self.query_list = os.listdir(self.query_path)

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        label = self.label[idx]

        data = dict()
        data = self.bind_video(label, data)
        data = self.bind_query(label, data)
        
        if 'relevant_windows' in label:
            data = self.bind_boundary(label, data)

        if 'relevant_windows' in label or 'saliency_scores' in label:
            data = self.bind_saliency(label, data)

        if self.pseudo_query_dir is not None:
            data = self.bind_pseudo_query(label, data)

        data['duration'] = DataContainer(label['duration'], cpu_only=True)
        data['label'] = DataContainer(label, cpu_only=True)
        data['fps'] = DataContainer(self.fps, cpu_only=True)
        return data
        
    
    
    def bind_video(self, label, data):
        vid = label['vid']
        npz_path = nncore.join(self.cache_path, f'{vid}.npz')
        vid_duration = int(label['duration'] * self.fps)

        try:
            video_dict = _open_npz_from_disk(npz_path)
        except (OSError, zipfile.BadZipFile, ValueError) as e:
            raise RuntimeError(
                f'Failed to read video features npz (corrupt disk/NFS?): '
                f'vid={vid!r} path={npz_path!r}'
            ) from e

        try:
            if 'visual_feats_interm_pooled' in video_dict:
                arr = np.asarray(video_dict['visual_feats_interm_pooled'])
                visual_feats_interm_pooled = arr[:vid_duration, :, :]
                visual_feats_interm_pooled = einops.rearrange(visual_feats_interm_pooled, 't k c -> k t c')[-4:,:,:] # vision_interm_embs: shape (depth, tgt_vid_len, d_model)
                visual_feats_interm_pooled = torch.from_numpy(visual_feats_interm_pooled)
                data['visual_feats_interm_pooled'] = DataContainer(visual_feats_interm_pooled, pad_value=float('inf'))
        finally:
            video_dict.close()

        return data

    def bind_query(self, label, data):
        
        # Option1 Default: Take the text features from the correspondig query
        qid = label['qid']
        npz_path = nncore.join(self.query_path, f'{qid}.npz')

        try:
            query_dict = _open_npz_from_disk(npz_path)
        except (OSError, zipfile.BadZipFile, ValueError) as e:
            raise RuntimeError(
                f'Failed to read query features npz (corrupt disk/NFS?): '
                f'qid={qid!r} path={npz_path!r}'
            ) from e

        try:
            text_feats = np.asarray(query_dict['text_feats'])[-4:, :, :]
            text_feats = torch.from_numpy(text_feats)
        finally:
            query_dict.close()

        data['txt_feats'] = DataContainer(text_feats, pad_value=float('inf'))

        return data

    def bind_pseudo_query(self, label, data):
        qid = label['qid']
        pt_path = os.path.join(self.pseudo_query_dir, f'{qid}.pt')

        if os.path.isfile(pt_path):
            pq_dict = torch.load(pt_path, map_location='cpu')
            pq_feats = pq_dict['pseudo_query_feats']            # [Lg, D_clip]
        else:
            pq_feats = torch.zeros(self._DEFAULT_PQ_LG, self._DEFAULT_PQ_DIM)

        data['pseudo_queries'] = DataContainer(pq_feats, pad_value=float('inf'))
        return data

    def bind_boundary(self, label, data):
        max_time = data['visual_feats_interm_pooled'].data.size(1) / self.fps
        boundary = torch.Tensor(label['relevant_windows'])  # Array of relevant windows (n * 2)
        boundary = boundary.clamp(min=0, max=max_time)

        inds = boundary[:, 1] - boundary[:, 0] < 0
        for idx in inds.nonzero()[:, 0]:
            boundary[idx] = boundary[idx].roll(1)

        # Discard very small segments (below the frame rate)
        inds = boundary[:, 1] - boundary[:, 0] < 1 / self.fps
        for idx in inds.nonzero()[:, 0]:
            center = boundary[idx].sum() / 2
            center = center.clamp(min=0.5 / self.fps, max=max_time - 0.5 / self.fps)
            boundary[idx, 0] = center - 0.5 / self.fps
            boundary[idx, 1] = center + 0.5 / self.fps
        
        data['boundary'] = DataContainer(boundary, pad_value=float('inf'))
        return data

    def bind_saliency(self, label, data):
        num_clips = data['visual_feats_interm_pooled'].data.size(1)
        
        if 'saliency_scores' in label and 'relevant_clip_ids' in label:
            saliency = torch.zeros(int(label['duration'] * self.fps))
            for idx, score in zip(label['relevant_clip_ids'], label['saliency_scores']):
                saliency[idx] = sum(score) / self.max_saliency
            assert saliency.size(0) >= num_clips and saliency.size(0) - num_clips < 5

            saliency = saliency[:num_clips]
        else:
            boundary_ind = data['boundary'].data * self.fps
            pos_clips = []
            for bnd in boundary_ind.tolist():
                pos_clips += list(range(math.ceil(bnd[0]), math.ceil(bnd[1])))
            assert len(pos_clips) > 0
            saliency = torch.zeros(num_clips)
            saliency[pos_clips] = 1

        pos_clip = torch.LongTensor(random.sample(saliency.nonzero()[:, 0].tolist(), 1))
        pos_clip2 = torch.LongTensor(random.sample(saliency.nonzero()[:, 0].tolist(), 1))

        if (1-saliency).nonzero().size(0) == 0:
            neg_clip = pos_clip
            neg_clip2 = pos_clip2
        else:
            neg_clip = torch.LongTensor(random.sample((1 - saliency).nonzero()[:, 0].tolist(), 1))
            neg_clip2 = torch.LongTensor(random.sample((1 - saliency).nonzero()[:, 0].tolist(), 1))
    
        data['saliency'] = DataContainer(saliency)
        data['pos_clip'] = DataContainer(pos_clip)
        data['pos_clip2'] = DataContainer(pos_clip2)
        data['neg_clip'] = DataContainer(neg_clip)
        data['neg_clip2'] = DataContainer(neg_clip2)

        return data

    def evaluate(self,
                 blobs,
                 nms_cfg=dict(type='normal', thres=0.7),
                 dump_template=None,
                 logger=None):
        assert len(blobs) == len(self)

        out = []
        for blob in blobs:
            lab = _unwrap_blob_label(blob['label'])
            pred = dict(vid=lab['vid'], qid=lab['qid'])

            if 'boundary' in blob:
                bnd = blob['boundary']

                if nms_cfg is not None:
                    assert nms_cfg['type'] in ('normal', 'linear', 'gaussian')

                    # 1. clamp regression ranges
                    _dur = float(lab['duration'])
                    inds = bnd[:, 1] <= _dur
                    bnd[:, :2] = bnd[:, :2].clamp(min=0, max=_dur)

                    # 2. round boundaries to units
                    if self.unit is not None and self.unit > 0:
                        bnd[inds, :2] = torch.round(bnd[inds, :2] / self.unit) * self.unit

                    for i in range(bnd.size(0)):
                        max_idx = bnd[i:, -1].argmax(dim=0) # find max score
                        bnd = nncore.swap_element(bnd, i, max_idx + i)
                        iou = temporal_iou(bnd[i, None, :-1], bnd[i + 1:, :-1])[0]

                        if nms_cfg['type'] == 'normal':
                            bnd[i + 1:, -1][iou >= nms_cfg['thres']] = 0
                        elif nms_cfg['type'] == 'linear':
                            bnd[i + 1:, -1] *= 1 - iou
                        else:
                            bnd[i + 1:, -1] *= (-iou.pow(2) / nms_cfg['sigma']).exp()

                    _, inds = bnd[:, -1].sort(descending=True)
                    bnd = bnd[inds]

                pred['pred_relevant_windows'] = bnd.tolist()
                    
            if 'saliency' in blob:
                pred['pred_saliency_scores'] = blob['saliency'].tolist()
                
            out.append(pred)

        if dump_template is not None:
            out_path = dump_template.format('val' if 'val' in self.label_path else 'test')
            logger.info(f'Dumping inference outputs to {out_path}...')
            nncore.dump(out, out_path)
            return

        label = nncore.load(self.label_path)
        results = vtg_eval(out, label)['brief']

        return results