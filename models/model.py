# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.
import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS, build_loss, build_model
from .segment_ops import segment_cw_to_t1t2
import copy
import einops

from .transformer_dn import Transformer
from models.ops.roi_align import ROIAlign
from .dn_components import inverse_sigmoid, prepare_for_dn, dn_post_process


def _unwrap_data_container(x):
    """解包 DataContainer（nncore / mmcv 等）。不用 isinstance，避免多进程下类对象不一致。"""
    while x is not None and type(x).__name__ == 'DataContainer' and hasattr(x, 'data'):
        x = x.data
    return x


def _duration_to_scale_tensor(duration, ref_tensor):
    """将 ``duration`` 转为可与 ``boundary`` 相乘的 0 维标量张量（与 ref 同 device/dtype）。

    eval / dump 时 collate 后 ``duration`` 可能是 ``float`` / ``list`` / 0 维 ``Tensor`` /
    ``Tensor([B])`` 等；原 ``data['duration'][0]`` 在标量或非张量上会触发
    ``TypeError`` / ``IndexError``。
    """
    x = _unwrap_data_container(duration)
    while isinstance(x, (list, tuple)):
        if len(x) == 0:
            raise ValueError('duration: empty sequence after unwrap')
        x = x[0]
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            raise ValueError('duration: empty tensor')
        val = x.detach().reshape(-1)[0].item()
    else:
        val = float(x)
    return torch.as_tensor(val, device=ref_tensor.device, dtype=ref_tensor.dtype)


def _collate_to_batch_tensor(x, ref_ndim=4):
    """将 DataContainer / list[tensor] / 缺 batch 维的张量统一为带 batch 维的 Tensor。

    nncore Engine 在 eval / DDP 等路径下，collate 后有时仍为 ``list``（单元素或多元素），
    或单样本为 ``(K, …)`` 未带 ``B`` 维；此处与训练时 ``(B, K, …)`` 对齐。
    """
    x = _unwrap_data_container(x)
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            raise ValueError('_collate_to_batch_tensor: empty sequence')
        if len(x) == 1:
            x = x[0]
        else:
            elems = [
                e if isinstance(e, torch.Tensor) else torch.as_tensor(e, dtype=torch.float32)
                for e in x
            ]
            x = torch.stack(elems, dim=0)
    if not isinstance(x, torch.Tensor):
        raise TypeError(
            '_collate_to_batch_tensor: expected torch.Tensor after unwrapping, '
            f'got {type(x)!r}'
        )
    if x.dim() == ref_ndim - 1:
        x = x.unsqueeze(0)
    return x


def _roi_align_device(visual_feats, out_coord_last, coll_last_last):
    """Align1D 仅支持 CUDA；优先用已在 GPU 上的激活张量推断 device。

    勿用 ``next(model.parameters()).device``：参数遍历顺序里可能出现仍留在 CPU 的子模块，
    会把 ROI 特征错误地 .to(cpu)，从而触发 ``input must be a CUDA tensor``。
    """
    for t in (visual_feats, out_coord_last, coll_last_last):
        if isinstance(t, torch.Tensor) and t.is_cuda:
            return t.device
    raise RuntimeError(
        'Align1D ROIAlign 需要 CUDA 上的张量，但 visual_feats / out_coord / coll_last '
        '均未在 GPU 上。请确认 Engine 已将模型与 batch 放到 CUDA。'
    )


def _first_cuda_param_device(module):
    """返回模块中第一个已在 CUDA 上的参数或 buffer 所在 device；若全在 CPU 则返回 None。"""
    for p in module.parameters():
        if p.is_cuda:
            return p.device
    for b in module.buffers():
        if b.is_cuda:
            return b.device
    return None


_CLIP_ARCHS = {
    'ViT-B/32': (768, 512, 50),
    'ViT-B/16': (768, 512, 197),
    'ViT-L/14': (1024, 768, 50),
    'ViT-L/14-336px': (1024, 768, 577),
    'internVideo-1B': (768, 1024, 50), # In this version, we don't take the CLS. We apply a learnable pooling that outputs a dimension 768. Problem: The pooling was only learned for the last level
}


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k)
                                    for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.dropout(F.relu(layer(x)), 0.0) if i < self.num_layers - 1 else layer(x)
        return x

@MODELS.register()
class R2Tuning(nn.Module):

    def __init__(self,
                 arch='ViT-B/32',
                 dims=256,
                 diff_model_per_layer=False,
                 iter_update=True,
                 use_aux_loss=False,
                 use_learnable_tgt=False,
                 num_queries=30,
                 use_dn_detr=False,
                 adapter_cfg=None,
                 pooling_cfg=None,
                 loss_cfg=None,
                 pin_cfg=None,
                 prompt_pool_cfg=None,
                 prompt_inject_layers='all',
                 **kwargs):
        # nncore build_model 在 dist=True 时会传入 dist、dp_cfg 等，由框架处理 DDP，构造器侧忽略即可
        super(R2Tuning, self).__init__()
        self.cfg = _CLIP_ARCHS[arch]
        self.adapter = build_model(adapter_cfg, dims, self.cfg[:2])
        self.use_aux_loss = use_aux_loss
        self.iter_update = iter_update
        self.use_learnable_tgt = use_learnable_tgt
        self.use_dn_detr = use_dn_detr
        self.dims = dims

        self.pooling = build_model(pooling_cfg, dims)
        self.loss = build_loss(loss_cfg)

        # 伪查询中间网络: 与 R2Block 共用 _CLIP_ARCHS 的 (C_v, C_txt, …): 视觉 C_v、预提取文本 C_txt;
        # 离线伪查询多为 CLIP 768, 与 txt_feats 维数可不同, 故 PIN 内分 pseudo_proj / query_txt_proj.
        if pin_cfg is not None:
            c_v_dim, c_txt_dim, _ = self.cfg
            pin_kwargs = dict(pin_cfg)
            pin_kwargs.pop('type', None)
            pin_kwargs.pop('c_q', None)  # 勿与 c_q_query 混用
            pin_kwargs.setdefault('c_v', c_v_dim)
            pin_kwargs.setdefault('c_q_query', c_txt_dim)
            pin_kwargs.setdefault('c_q_pseudo', 768)
            from .pin import PINNetwork
            self.pin = PINNetwork(**pin_kwargs)
        else:
            self.pin = None

        # 全局先验提示池 (论文第四章 4.3); 通道维与 PIN.d_h / decoder.d_model 共享, 默认 256.
        # c_q 取 _CLIP_ARCHS 中真实查询文本的输出维 (internVideo-1B 为 1024),
        # 与 R2Block.query_map 的输入维一致, 与 PIN.pseudo_proj (768->256) 不冲突.
        if prompt_pool_cfg is not None:
            _, c_txt_dim, _ = self.cfg
            pp_kwargs = dict(prompt_pool_cfg)
            pp_kwargs.pop('type', None)
            pp_kwargs.setdefault('c_q', c_txt_dim)
            pp_kwargs.setdefault('d_h', dims)
            from .prompt_pool import PromptPool
            self.prompt_pool = PromptPool(**pp_kwargs)
        else:
            self.prompt_pool = None
        # 多层注入模式: 'all' (论文 4.4.1 默认) 或 'last' (表 4.6 多层注入 × 的消融)
        self.prompt_inject_layers = prompt_inject_layers
        
        # Modules related to the decoder
        self.num_queries = num_queries
        self.query_dim = 2
        self.num_classes = 2    # 1 action class and 1 "no_object" class
        self.decoder = Transformer(return_intermediate_dec=True,
                        d_model=dims,
                        nhead=8, 
                        num_queries=self.num_queries,
                        dropout=0.5,
                        activation="relu",
                        query_scale_type='cond_elewise',
                        diff_model_per_layer=diff_model_per_layer,  # Was this working fine?? (before set to False by default)
                        dim_feedforward=dims,   
                        num_decoder_layers=4,
                        two_stage='none',  
                        embed_init_tgt=use_learnable_tgt,)
        
        self.refpoint_embed = nn.Embedding(self.num_queries, self.query_dim)    # Default init is normal(0,1).  
        self.label_enc = nn.Embedding(self.num_classes + 1, self.dims-1)  # # for indicator
        
        if self.use_learnable_tgt:
            self.tgt_embed = nn.Embedding(self.num_queries, dims-1)
        
        self.pos = build_model(adapter_cfg['pos_cfg'], dims=dims)

        # Other modules that were already there
        self.class_head = nn.Linear(dims, self.num_classes) # This includes the action classes and a no-object class
        self.coord_head = MLP(dims, dims, 2, 3)
        
        # Modules for actionness
        self.roi_size = 16
        self.roi_scale = 0
        self.roi_extractor = ROIAlign(self.roi_size, self.roi_scale)
        self.actionness_pred = nn.Sequential(
                nn.Linear(self.roi_size * dims, dims),
                nn.ReLU(inplace=True),
                nn.Linear(dims, dims),
                nn.ReLU(inplace=True),
                nn.Linear(dims, 1),
                nn.Sigmoid()
            )
        
        self.diff_model_per_layer = diff_model_per_layer
        if self.diff_model_per_layer:
            # Replicate to every layer so that we can apply intermediate losses
            self.class_heads = nn.ModuleList([copy.deepcopy(self.class_head) for _ in range(adapter_cfg['k'])])
            self.coord_heads = nn.ModuleList([copy.deepcopy(self.coord_head) for _ in range(adapter_cfg['k'])])
        else:
            self.class_heads = self.class_head
            self.coord_heads = self.coord_head

        if self.iter_update:
            self.decoder.decoder.bbox_embed = self.coord_heads
        
        
        if self.decoder.two_stage != 'none':
            # We need this to be able to do RoI-based proposals
            self.decoder.enc_out_class_embed = copy.deepcopy(self.class_head)
            self.decoder.enc_out_bbox_embed = copy.deepcopy(self.coord_head)
            
            
    def train(self, mode=True):
        super(R2Tuning, self).train(mode=mode)
        if hasattr(self, 'clip'):
            self.clip.eval()

    def _to_roi_align_format(self, rois, T, scale_factor=1):
        '''Convert RoIs to RoIAlign format.
        Params:
            RoIs: normalized segments coordinates, shape (batch_size, num_segments, 2)
            T: length of the video feature sequence
        '''
        # transform to absolute axis
        B, N = rois.shape[:2]
        rois_center = rois[:, :, 0:1]
        rois_size = rois[:, :, 1:2] * scale_factor
        rois_abs = torch.cat(
            (rois_center - rois_size/2, rois_center + rois_size/2), dim=2) * T
        # expand the RoIs
        rois_abs = torch.clamp(rois_abs, min=0, max=T)  # (N, T, 2)
        # add batch index
        batch_ind = torch.arange(0, B).view((B, 1, 1)).to(rois_abs.device)
        batch_ind = batch_ind.repeat(1, N, 1)
        rois_abs = torch.cat((batch_ind, rois_abs), dim=2)
        # NOTE: stop gradient here to stablize training
        return rois_abs.view((B*N, 3)).detach()


    def forward(self, data, mode='test'):
        # 4 卡 DDP / eval collate 时部分字段仍为 DataContainer 或 list[tensor]，需解包并补 batch 维
        for _k in (
            'visual_feats_interm_pooled', 'txt_feats', 'pseudo_queries',
            'boundary', 'saliency', 'pos_clip', 'pos_clip2', 'neg_clip', 'neg_clip2',
            'duration',
        ):
            if _k not in data:
                continue
            if _k == 'visual_feats_interm_pooled':
                data[_k] = _collate_to_batch_tensor(data[_k], ref_ndim=4)
            elif _k == 'txt_feats':
                data[_k] = _collate_to_batch_tensor(data[_k], ref_ndim=4)
            elif _k == 'pseudo_queries':
                data[_k] = _collate_to_batch_tensor(data[_k], ref_ndim=3)
            else:
                data[_k] = _unwrap_data_container(data[_k])

        # visual_feats_cls: B, K1, T, C where C is 1408
        # visual_feats_mean: B, C where C is 1408
        # visual_feats_interm_pooled: B, K1, T, C' where C' is 768
        # txt_feats: B, K2, L, C
        # txt_feats_pooled: B, C     
        
        # Default features to used. Those extracted with the AdaptivePooling
        visual_feats = data['visual_feats_interm_pooled']
        txt_feats = data['txt_feats']
        txt_feats = txt_feats[:, :, 1:]   # Discard the CLS token

        # nncore eval 常把 DataLoader batch 留在 CPU；若权重已在 GPU，将离线特征迁过去
        _cuda_dev = _first_cuda_param_device(self)
        if _cuda_dev is not None:
            if not visual_feats.is_cuda:
                visual_feats = visual_feats.to(_cuda_dev, non_blocking=True)
            if not txt_feats.is_cuda:
                txt_feats = txt_feats.to(_cuda_dev, non_blocking=True)
            _pq = data.get('pseudo_queries')
            if isinstance(_pq, torch.Tensor) and not _pq.is_cuda:
                data['pseudo_queries'] = _pq.to(_cuda_dev, non_blocking=True)
            _bd = data.get('boundary')
            if isinstance(_bd, torch.Tensor) and not _bd.is_cuda:
                data['boundary'] = _bd.to(_cuda_dev, non_blocking=True)
            _dur = data.get('duration')
            if isinstance(_dur, torch.Tensor) and not _dur.is_cuda:
                data['duration'] = _dur.to(_cuda_dev, non_blocking=True)
        
        
        # video: B, K1, T, C1
        # query: B, K2, L, C2
        video_msk = torch.where(visual_feats[:,0,:,0].isfinite(), 1, 0)    # B, T, 1 (1 for valid, 0 for invalid)
        query_msk = torch.where(txt_feats[:,0,:,0].isfinite(), 1, 0)   # B, L, 1    (1 for valid, 0 for invalid)

        visual_feats[~visual_feats.isfinite()] = 0    # B, K1, T, C
        txt_feats[~txt_feats.isfinite()] = 0    # B, K2, L, C

        b, k1, t, _ = visual_feats.size()
        b, k2, l, _ = txt_feats.size()

        video_emb = visual_feats.float()
        query_emb = txt_feats.float()

        # ---------- 伪查询中间网络 (论文 3.4) ----------
        # 仅重写视觉张量, 不动文本支与下游 adapter/decoder
        pin_loss_recon = None
        pin_v_emb = None
        pin_p_emb = None
        pin_p_tilde = None
        if self.pin is not None:
            pseudo_q = data.get('pseudo_queries', None)
            if pseudo_q is not None:
                pseudo_q = pseudo_q.float()
            video_emb, pin_loss_recon, pin_v_emb, pin_p_emb, pin_p_tilde = self.pin(
                video_emb, query_emb, pseudo_q,
                video_msk, query_msk, mode=mode,
            )
        # ----------------------------------------------

        # ---------- 全局先验提示 (论文第四章 4.3) ----------
        # 从真实查询特征中检索池内提示, 训练时与 PIN 投影后的伪查询协同提炼,
        # 推理时旁路提炼步骤直接以软检索输出充当 P_prior.
        prompt_prior = None
        if self.prompt_pool is not None:
            # 真实查询最深层特征 (已去掉 [CLS]): (B, L-1, C_q)
            txt_last = query_emb[:, -1].float()
            prompt_prior, _alpha = self.prompt_pool(
                txt_last, query_msk, P_tilde=pin_p_tilde, mode=mode,
            )
        # --------------------------------------------------

        pos_clip = None
        video_emb_raw, video_emb, query_emb, coll_v, coll_q, coll_last, coll_decoder = self.adapter(video_emb,
                                                                                                    query_emb,
                                                                                                    video_msk, 
                                                                                                    query_msk,
                                                                                                    pos_clip)
        embedweight = self.refpoint_embed.weight
        pos_embed = self.pos(coll_last[0])
        

        # ----------------- Predict the saliency scores -----------------
        pred_sal_scores = []
        for i in range(len(coll_last)):
            last_i = coll_last[i].float()
            query_i = self.pooling(coll_q[i].float(), query_msk)    # B, C
            pred_sal_scores.append(F.cosine_similarity(last_i, query_i, dim=-1))
        
        # ---------------------------------------------------------------
        tgt_all_embed = None
        attn_mask = None
        
        # Default from the original paper
        dn_args = {'targets': data, 
                    'scalar': 5, 
                    'label_noise_scale':0.0, # We don't want to add noise to the labels since we only have the class "action" 
                    'box_noise_scale':0.4, 
                    'num_patterns':0}
        
        if self.use_learnable_tgt:
            tgt_all_embed = self.tgt_embed.weight
        else:            
            # If we use pure query selection, then both the references and the target must be initialized to None
            # If we use mixed query selection, then the target must be initialized to the learnable ones, while the references are None
            tgt_all_embed = None
        
        if self.decoder.two_stage == 'dino':
            refanchor = None
        else:
            refanchor = embedweight


        is_not_test = mode != 'test'  
        tgt_all_embed, embedweight, attn_mask, mask_dict = prepare_for_dn(dn_args, tgt_all_embed, refanchor,b, is_not_test, self.num_queries, self.num_classes, self.dims, self.label_enc)
        
        
        # DN-DETR noisy query 部分长度: 用于解码器中前缀 token 的 attn_mask 隔离 (Fix Bug 1)
        _dn_pad_size = int(mask_dict.get('pad_size', 0)) if isinstance(mask_dict, dict) else 0

        coll_tgt, reference = self.decoder(memory_list = coll_decoder, 
                                           coll_v = coll_v,
                                           coll_q=coll_q,
                                           txt_msk=~(query_msk.bool()),
                                           mask=video_msk, 
                                           refpoint_embed=embedweight,  
                                           pos_embed=pos_embed,
                                           tgt = tgt_all_embed,
                                           att_mask = attn_mask,
                                           prompt_prior=prompt_prior,
                                           inject_layers=self.prompt_inject_layers,
                                           dn_pad_size=_dn_pad_size,) 
        
        # coll_tgt has shape (K, B, num_queries_extended, C)
        
        # DAB-DETR
        reference_before_sigmoid = inverse_sigmoid(reference)
        outputs_coords = []
        for lvl in range(coll_tgt.shape[0]):
            if self.diff_model_per_layer:
                tmp = self.coord_heads[lvl](coll_tgt[lvl])
            else:
                tmp = self.coord_heads(coll_tgt[lvl])
                
            tmp[..., :self.query_dim] += reference_before_sigmoid[lvl]
            outputs_coord = tmp.sigmoid()
            outputs_coords.append(outputs_coord)
        out_coord = torch.stack(outputs_coords)
        
        
        # Apply the classification head to all the layers
        if self.diff_model_per_layer:
            out_class = torch.stack([head(coll_tgt[i].float()) for i, head in enumerate(self.class_heads)], dim=0)    # K, B, num_queries, num_classes (including no-class)
        else:
            out_class = torch.stack([self.class_heads(coll_tgt[i].float()) for i in range(coll_tgt.shape[0])], dim=0)    # K, B, num_queries, num_classes (including no-class)
        
        # Perform RoIAlign (following TadTR) and predict the IOU
        b, n = out_coord[-1].shape[:2]  # B, num_queries
        # Align1D 仅 CUDA；用激活张量上的 device，避免 next(parameters) 误指向 CPU 子模块
        _roi_dev = _roi_align_device(visual_feats, out_coord[-1], coll_last[-1])
        origin_feat = einops.rearrange(
            coll_last[-1].float().to(_roi_dev), 'b t c -> b c t')
        rois = self._to_roi_align_format(
            out_coord[-1].float().to(_roi_dev), origin_feat.shape[2], scale_factor=1.5)
        roi_features = self.roi_extractor(origin_feat, rois)
        roi_features = roi_features.view((b, n, -1))
        pred_actionness = self.actionness_pred(roi_features)
        
        # dn post process
        out_class, out_coord, pred_actionness = dn_post_process(out_class, out_coord, pred_actionness, mask_dict)

        with torch.autocast('cuda', enabled=False):
            video_emb = video_emb.float()
            query_emb = self.pooling(query_emb.float(), query_msk)
            
            output = dict(_avg_factor=b)

            if mode != 'test':
                data['coll_v'] = [e.float() for e in coll_v]
                data['coll_q'] = [self.pooling(e.float(), query_msk) for e in coll_q]
                data['coll_last'] = [e.float() for e in coll_last]

                data['video_emb'] = video_emb
                data['query_emb'] = query_emb
                data['video_msk'] = video_msk
                
                # Add the saliency scores
                data['pred_sal_scores'] = pred_sal_scores
                
                data['out_class'] = out_class[-1]
                data['out_coord'] = out_coord[-1]
                data['out_iou'] = pred_actionness
                data['mask_dict'] = mask_dict

                # PIN 输出供 loss 模块聚合 (论文 3.4.1 L_recon 与 3.4.3 L_con)
                if pin_loss_recon is not None:
                    data['pin_loss_recon'] = pin_loss_recon
                if pin_v_emb is not None and pin_p_emb is not None:
                    data['pin_v_emb'] = pin_v_emb
                    data['pin_p_emb'] = pin_p_emb
                
                
                if self.use_aux_loss:
                    aux = self._set_aux_loss(out_class[:-1], out_coord[:-1])
                    data['aux_outputs'] = aux

                output = self.loss(data, output, use_dn_detr=self.use_dn_detr)

            if mode != 'train':
                assert b == 1, 'batch size larger than 1 is not supported for inference'
                # eval / dump 时 collate 后 label 可能仍为 DataContainer，不能直接 [0]
                _lab_raw = _unwrap_data_container(data.get('label', None))
                if _lab_raw is None:
                    _lab0 = None
                elif isinstance(_lab_raw, (list, tuple)):
                    _lab0 = _lab_raw[0] if len(_lab_raw) > 0 else None
                else:
                    _lab0 = _lab_raw
                output['_out'] = dict(label=_lab0)

                saliency = pred_sal_scores[-1][0]    # num_queries (Take the final prediciton of the saliency scores)
                output['_out']['saliency'] = saliency

                # Select only the action class
                out_class = out_class[-1].softmax(-1)[0,:,0] # num_queries, num_classes (num_classes = 2 given the action and no-object class)
                
                actionness = (out_class * pred_actionness[0,:,0]).sqrt().unsqueeze(-1)    # num_queries TODO: I fixed the pred_actionnes from [0,:] to [0,:,0] to avoid a bug that created a matrix of shape n_queries x n_queries
                output['_out']['actionness'] = actionness
                
                # Transform the coord_head output to the original coordinates
                boundary = segment_cw_to_t1t2(out_coord[-1])[0] # In the range [0, 1] in the format start-end
                
                # Clamp the boundary to the range [0, 1]
                boundary = boundary.clamp(min=0, max=1)
                
                _dur_s = _duration_to_scale_tensor(data['duration'], boundary)
                boundary = boundary * _dur_s   # In the range [0, T] and shape: num_queries, 2
                boundary = torch.cat((boundary, actionness), dim=-1)  # num_queries, 3 TODO: Why does the actionness has shape num_queries x 30??
                output['_out']['boundary'] = boundary
        return output
    
    
    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'out_class': a, 'out_coord': b}
                for a, b in zip(outputs_class, outputs_coord)]

    def apply_pin_lr_scale(self, eta: float = 0.1):
        """对伪查询中间网络模块注册反向梯度缩放钩子, 实现独立有效学习率 (论文 3.4.3)."""
        if self.pin is None:
            return 0
        return self.pin.register_grad_scale_hook(eta)

    def apply_prompt_pool_lr_scale(self, eta: float = 0.1):
        """对全局先验提示池模块注册反向梯度缩放钩子 (论文 4.4.3, eta_p 默认 0.1)."""
        if self.prompt_pool is None:
            return 0
        return self.prompt_pool.register_grad_scale_hook(eta)