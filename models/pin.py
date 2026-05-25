# 伪查询中间网络 (Pseudo-Query Intermediate Network, 中文全称: 伪查询中间网络)
#
# 对应硕士学位论文第三章 3.4 节. 该模块插在视觉主干 InternVideo2 与下游 R2Block adapter 之间,
# 仅对视觉特征张量 F_v 进行重写, 文本支与下游解码器完全不动. 包含三个核心子组件:
#   1. 基于掩码重构的伪查询特征增强 (3.4.1)
#   2. 跨模态交叉注意力融合 (3.4.2, 训练 K/V 来自伪查询; 推理 K/V 来自真实查询)
#   3. 双向 InfoNCE 对比对齐 (3.4.3, 在模型内部计算 v_i, p_i, 由 loss 模块完成最终损失)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS


def _drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return _drop_path(x, self.drop_prob, self.training)


class _Phi(nn.Module):
    """Phi_proj: 把视觉主干特征非线性投影到 D_h 隐空间, 用于填补被掩码的伪查询 token."""

    def __init__(self, c_v: int, d_h: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(c_v),
            nn.Linear(c_v, d_h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_h, d_h),
        )

    def forward(self, x):
        return self.net(x)


class _CrossAttn(nn.Module):
    """单层多头交叉注意力. Q 来自视觉, K/V 来自伪查询或真实查询."""

    def __init__(self, d_h: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_h % n_heads == 0, 'd_h must be divisible by n_heads'
        self.n_heads = n_heads
        self.d_head = d_h // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.w_q = nn.Linear(d_h, d_h)
        self.w_k = nn.Linear(d_h, d_h)
        self.w_v = nn.Linear(d_h, d_h)
        self.w_o = nn.Linear(d_h, d_h)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, q, kv, kv_mask=None):
        # q: (B, T, D_h); kv: (B, L, D_h); kv_mask: (B, L) 1=valid, 0=invalid
        B, T, _ = q.shape
        L = kv.size(1)
        H, D = self.n_heads, self.d_head

        q = self.w_q(q).view(B, T, H, D).transpose(1, 2)        # (B, H, T, D)
        k = self.w_k(kv).view(B, L, H, D).transpose(1, 2)        # (B, H, L, D)
        v = self.w_v(kv).view(B, L, H, D).transpose(1, 2)        # (B, H, L, D)

        attn = (q @ k.transpose(-2, -1)) * self.scale            # (B, H, T, L)
        if kv_mask is not None:
            attn = attn.masked_fill(kv_mask[:, None, None, :] == 0, float('-inf'))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ v                                            # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, H * D)
        return self.w_o(out)


@MODELS.register()
class PINNetwork(nn.Module):
    """伪查询中间网络.

    与论文 3.4 节严格对齐.     输入:
        F_v        : (B, K=4, T, C_v)  视觉主干输出 (与 R2Block 的 C_v 一致, internVideo-1B 为 768)
        F_q        : (B, K=4, L, C_q_query)  预提取查询特征 (已剔除 [CLS], internVideo-1B 为 1024)
        P          : (B, L_g, C_q_pseudo)  离线伪查询 (CLIP ViT-L/14 文本维 768, 与 F_q 可不同)
        video_msk  : (B, T)
        query_msk  : (B, L)
        mode       : 'train' | 'val' | 'test'

    输出:
        F_out      : (B, K=4, T, C_v) 增强后的视觉张量
        loss_recon : 标量 tensor; 训练态非空, 推理态返回 0
        v_emb      : (B, D_h) 用于对比损失的视觉端表征
        p_emb      : (B, D_h) 用于对比损失的伪查询端表征
        p_tilde    : (B, L_g, D_h) 投影到 D_h 的伪查询特征; 推理或无伪查询时为 None.
                     供第四章全局先验提示模块 (PromptPool) 复用, 见论文式 4.5.
    """

    def __init__(
        self,
        c_v: int = 768,
        c_q_pseudo: int = 768,
        c_q_query: int = 1024,
        d_h: int = 256,
        n_heads: int = 8,
        n_levels: int = 4,
        mask_ratio: float = 0.3,
        drop_path: float = 0.1,
        gamma_init: float = 1e-4,
        attn_dropout: float = 0.0,
        phi_dropout: float = 0.1,
        use_pq_fusion: bool = True,
        use_mask_recon: bool = True,
        use_contrast: bool = True,
        **kwargs,
    ):
        super().__init__()
        # 忽略历史配置里的 c_q（易与真实 query 维混淆）
        kwargs.pop('c_q', None)
        self.c_v = c_v
        self.c_q_pseudo = c_q_pseudo
        self.c_q_query = c_q_query
        self.d_h = d_h
        self.n_levels = n_levels
        self.mask_ratio = mask_ratio
        self.use_pq_fusion = use_pq_fusion
        self.use_mask_recon = use_mask_recon
        self.use_contrast = use_contrast

        # 伪查询 P 与 预提取查询 F_q 通道维可不同: 前者多为 CLIP 768, 后者随 arch 与 txt_feats 一致 (如 1024)
        self.pseudo_proj = nn.Linear(c_q_pseudo, d_h)
        self.query_txt_proj = nn.Linear(c_q_query, d_h)
        # 视觉端线性投影: C_v -> D_h, 供交叉注意力的 Q 输入
        self.video_proj = nn.Sequential(nn.LayerNorm(c_v), nn.Linear(c_v, d_h))

        # Phi_proj: 从视觉主干生成填补被掩码 token 的视觉语义词元 S_v (论文 3.4.1, 公式 3.5)
        self.phi_proj = _Phi(c_v, d_h, dropout=phi_dropout)

        # 共享的多头交叉注意力 (论文 3.4.2 图 3.4 之示意; 4 层独立重复时共享权重)
        self.cross_attn = _CrossAttn(d_h, n_heads=n_heads, dropout=attn_dropout)

        # 维度还原投影 W_proj: D_h -> C_v
        self.proj_back = nn.Linear(d_h, c_v)
        # 通道缩放向量 gamma in R^{C_v}, 初始为极小值 (论文 3.4.2 公式 3.7)
        self.gamma = nn.Parameter(torch.full((c_v,), float(gamma_init)))
        # DropPath 正则化
        self.drop_path = DropPath(drop_path)

        # 对比损失端口: 把 F_out 时序池化结果再投到 D_h 与 p_i 同维 (论文 3.4.3)
        self.v_to_h = nn.Sequential(nn.LayerNorm(c_v), nn.Linear(c_v, d_h))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _sanitize(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[~x.isfinite()] = 0
        return x

    def _make_mask(self, B: int, L_g: int, device, dtype=torch.bool):
        """构造每个样本独立的伯努利掩码; 至少保留 1 个 token 不被掩码以稳定训练."""
        if self.mask_ratio <= 0 or not self.use_mask_recon:
            return torch.zeros(B, L_g, device=device, dtype=dtype)
        prob = torch.full((B, L_g), self.mask_ratio, device=device)
        mask = torch.bernoulli(prob).bool()
        # 防止某行被全部掩码
        all_masked = mask.all(dim=-1)
        if all_masked.any():
            mask[all_masked, 0] = False
        return mask

    def forward(self, F_v, F_q, P, video_msk, query_msk, mode='train'):
        # ---- 0. 形状对齐与净化 ----
        # F_v: (B, K, T, C_v); F_q: (B, K, L, C_q_query); P: (B, L_g, C_q_pseudo)
        F_v = self._sanitize(F_v.float())
        F_q = self._sanitize(F_q.float())
        if P is not None:
            P = self._sanitize(P.float())
        B, K, T, _ = F_v.shape
        device = F_v.device

        # ---- 1. 文本投影 W_{q->h}: 伪查询与真实查询各一路, 统一到 D_h (论文 3.4.1) ----
        if P is not None and P.numel() > 0:
            P_tilde = self.pseudo_proj(P)                                    # (B, L_g, D_h)
            L_g = P_tilde.size(1)
        else:
            P_tilde = None
            L_g = 0

        # 真实查询: 取最深层, 维数与 txt_feats / R2Block query_map 一致
        F_q_last = F_q[:, -1]                                                # (B, L, C_q_query)
        Q_real = self.query_txt_proj(F_q_last)                               # (B, L, D_h)

        # ---- 2. 基于掩码重构的伪查询特征增强 (论文 3.4.1) ----
        loss_recon = F_v.new_zeros(())
        if P_tilde is not None and self.use_mask_recon and (mode == 'train'):
            mask = self._make_mask(B, L_g, device)                          # (B, L_g)
            # 用视觉主干最深层时序均值生成全局视觉语义向量 S_v_global, 再广播填补
            v_msk_f = video_msk.float()                                     # (B, T)
            denom = v_msk_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            F_pool = (F_v[:, -1] * v_msk_f.unsqueeze(-1)).sum(dim=1) / denom  # (B, C_v)
            S_v = self.phi_proj(F_pool).unsqueeze(1)                         # (B, 1, D_h)
            P_filled = torch.where(mask.unsqueeze(-1), S_v.expand_as(P_tilde), P_tilde)
            # L_recon: 让 S_v 在被掩码位置上重建原 P_tilde 的语义 (停止目标端梯度)
            tgt = P_tilde.detach()
            pred = S_v.expand_as(P_tilde)
            n_masked = mask.sum().clamp(min=1).float()
            loss_recon = ((pred - tgt) ** 2 * mask.unsqueeze(-1).float()).sum() / (n_masked * pred.size(-1))
        else:
            P_filled = P_tilde

        # ---- 3. 跨模态交叉注意力融合 (论文 3.4.2) ----
        # 训练: K/V 来自 P_filled (伪查询引导); 推理 (或消融 use_pq_fusion=False): K/V 来自真实查询
        if (mode == 'train') and self.use_pq_fusion and (P_filled is not None):
            kv = P_filled                                                    # (B, L_g, D_h)
            kv_mask = None                                                   # 伪查询无 padding
        else:
            kv = Q_real                                                      # (B, L, D_h)
            kv_mask = query_msk

        # 对 4 层独立重复 (共享权重, 与 R2Block 中 self.tem 共享一致的风格)
        F_out_levels = []
        for k in range(K):
            q = self.video_proj(F_v[:, k])                                   # (B, T, D_h)
            attn = self.cross_attn(q, kv, kv_mask=kv_mask)                   # (B, T, D_h)
            residual = self.proj_back(attn) * self.gamma                     # (B, T, C_v)
            F_out_k = F_v[:, k] + self.drop_path(residual)                   # (B, T, C_v)
            F_out_levels.append(F_out_k)
        F_out = torch.stack(F_out_levels, dim=1)                             # (B, K, T, C_v)

        # ---- 4. 对比对齐端口 (论文 3.4.3) ----
        # v_i: 取最深层 F_out 在 T 维做掩码均值, 再 LN+Linear 投到 D_h
        if self.use_contrast and (mode == 'train') and (P_filled is not None):
            v_msk_f = video_msk.float()
            denom = v_msk_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            v_pool = (F_out[:, -1] * v_msk_f.unsqueeze(-1)).sum(dim=1) / denom  # (B, C_v)
            v_emb = self.v_to_h(v_pool)                                         # (B, D_h)
            p_emb = P_filled.mean(dim=1)                                        # (B, D_h)
        else:
            v_emb = None
            p_emb = None

        # 训练时同步返回投影后的伪查询特征 P_tilde, 供第四章 PromptPool 提炼算子复用
        # (论文 4.3.2 / 式 4.5). 推理时 P_filled = P_tilde 但下游会旁路提炼, 故仍可返回.
        p_tilde = P_tilde if (P_tilde is not None and P_tilde.numel() > 0) else None

        return F_out, loss_recon, v_emb, p_emb, p_tilde

    # ---- 训练入口注册的梯度缩放钩子 (论文 3.4.3 末段; eta 默认 0.1) ----
    def register_grad_scale_hook(self, eta: float = 0.1):
        """对本模块所有可训练参数注册反向梯度缩放钩子, 实现独立有效学习率."""
        scale = float(eta)

        def _scale(grad):
            return grad * scale

        n = 0
        for p in self.parameters():
            if p.requires_grad:
                p.register_hook(_scale)
                n += 1
        return n
