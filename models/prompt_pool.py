# 全局先验提示池 (Global Prior Prompt Pool, GPP)
#
# 对应硕士学位论文第四章 4.3 - 4.4 节. 在第三章伪查询中间网络的基础上, 从查询特征侧出发
# 构建可学习的全局先验提示池, 通过软检索机制把训练集层面累积的宏观动作语义知识动态聚合
# 为先验向量 P_prior, 并以多层前缀注入的方式贯穿侧调优解码器所有层.
#
# 三个子组件 (用于消融, 详见论文表 4.6):
#   1. 基于软检索的可学习提示池设计 (4.3.1)
#   2. 基于伪查询特征的先验提示提炼 (4.3.2)
#   3. 全局先验提示的多层特征注入 (4.4.1, 由解码器侧实施, 见 transformer_dn.py)
#
# 接口约束: 训练时使用伪查询投影特征 P_tilde 参与提炼; 推理时旁路提炼步骤,
# 直接以 P_seed = sum_k alpha_k * B_k 充当 P_prior (见论文式 4.8).

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS


@MODELS.register()
class PromptPool(nn.Module):
    """全局先验提示池.

    Args:
        c_q (int): 真实查询文本特征通道数 (与 R2Block 的 query_map 输入一致).
            internVideo-1B 配置下 = 1024.
        d_h (int): 中间网络共享隐藏维度. 默认 256, 与 SDST 主干一致.
        K_p (int): 提示池组数 (论文表 4.1: Charades-STA 取 8).
        N_p (int): 单组提示向量长度 (论文表 4.1: 2).
        n_heads (int): 知识提炼阶段多头自注意力头数 (论文 4.5.1: H = 8).
        tau_p (float): 软检索温度系数 (论文表 4.1: 1.0). 越小越接近硬挑选.
        distill_dropout (float): 知识提炼阶段 self-attn 与 FFN 的 dropout (论文表 4.1: 0.1).
        max_pseudo_len (int): 伪查询投影序列的最大长度 (Charades 默认 231, 即 3 * 77).
        gate_init (float): 标量门控量 ξ 初始值, 用于稳定训练初期 (论文 4.3.2 末段).
        use_retrieval (bool): 是否启用基于查询的软检索. False 时退化为对池内向量做均匀加权
            (即所有 alpha = 1/K_p), 用作论文表 4.6 中 "提示池检索 ×" 的消融配置.
        use_distill (bool): 是否启用伪查询驱动的知识提炼. False 时直接 P_prior = P_seed,
            对应表 4.6 中 "知识提炼 ×" 的消融.
    """

    def __init__(
        self,
        c_q: int = 1024,
        d_h: int = 256,
        K_p: int = 8,
        N_p: int = 2,
        n_heads: int = 8,
        tau_p: float = 1.0,
        distill_dropout: float = 0.1,
        max_pseudo_len: int = 231,
        gate_init: float = 0.1,
        use_retrieval: bool = True,
        use_distill: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.c_q = c_q
        self.d_h = d_h
        self.K_p = K_p
        self.N_p = N_p
        self.n_heads = n_heads
        self.tau_p = float(tau_p)
        self.use_retrieval = bool(use_retrieval)
        self.use_distill = bool(use_distill)
        self.max_pseudo_len = int(max_pseudo_len)

        # ---- 1. 提示池张量 B \in R^{K_p \times N_p \times D_h} ----
        # 截断正态初始化, 方差 1/D_h (论文 4.3.1)
        std = 1.0 / math.sqrt(d_h)
        self.prompt_bank = nn.Parameter(torch.empty(K_p, N_p, d_h))
        nn.init.trunc_normal_(self.prompt_bank, std=std, a=-2.0 * std, b=2.0 * std)

        # ---- 2. 软检索映射模块 ----
        # 投影头 Phi_{q->c}: R^{C_q} -> R^{D_h} (论文式 4.2)
        self.phi_qc = nn.Linear(c_q, d_h)
        # 检索分类头 Phi_{cls}: D_h -> D_h -> K_p (两层全连接 + GELU, 论文 4.3.1)
        self.phi_cls = nn.Sequential(
            nn.Linear(d_h, d_h),
            nn.GELU(),
            nn.Linear(d_h, K_p),
        )

        # ---- 3. 知识提炼算子 (单层 MHSA + FFN, 论文式 4.6) ----
        # 位置嵌入: 前 N_p 行对应种子提示, 后 L_g 行对应伪查询投影 (论文 4.3.2)
        self.pos_seed = nn.Parameter(torch.zeros(N_p, d_h))
        self.pos_pseudo = nn.Parameter(torch.zeros(self.max_pseudo_len, d_h))
        nn.init.trunc_normal_(self.pos_seed, std=0.02)
        nn.init.trunc_normal_(self.pos_pseudo, std=0.02)

        # 标量门控量 ξ: 训练初期抑制伪查询噪声的过度记忆 (论文 4.3.2 末段 & 4.4.3)
        self.gate_xi = nn.Parameter(torch.tensor(float(gate_init)))

        # 预归一化 + 残差: 与变换器标准块对齐
        self.norm1 = nn.LayerNorm(d_h)
        self.mhsa = nn.MultiheadAttention(d_h, n_heads, dropout=distill_dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_h)
        self.ffn = nn.Sequential(
            nn.Linear(d_h, 4 * d_h),
            nn.GELU(),
            nn.Dropout(distill_dropout),
            nn.Linear(4 * d_h, d_h),
            nn.Dropout(distill_dropout),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # --------- 4.3.1: 基于软检索的可学习提示池 -----------------------------------
    def soft_retrieve(self, txt_last, query_msk):
        """从池中以软混合方式聚合出当前样本对应的种子提示.

        Args:
            txt_last: (B, L, C_q) 真实查询最深层文本特征 (已剔除 [CLS]).
            query_msk: (B, L) bool/int 掩码, 1=有效 token, 0=padding.

        Returns:
            P_seed: (B, N_p, D_h) 当前样本的种子提示向量序列.
            alpha:  (B, K_p) 软检索权重.
        """
        B = txt_last.size(0)
        # 掩码加权池化: 公式 4.2 的方括号内部
        msk_f = query_msk.float()
        denom = msk_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (txt_last * msk_f.unsqueeze(-1)).sum(dim=1) / denom  # (B, C_q)
        # Phi_{q->c} 投影到 D_h
        c_q_vec = self.phi_qc(pooled)                                  # (B, D_h)

        # 检索权重 (论文式 4.3); 关闭检索时退化为均匀权重 (1/K_p) 用作消融
        if self.use_retrieval:
            logits = self.phi_cls(c_q_vec) / max(self.tau_p, 1e-6)     # (B, K_p)
            alpha = F.softmax(logits, dim=-1)
        else:
            alpha = txt_last.new_full((B, self.K_p), 1.0 / self.K_p)

        # 种子提示向量 (论文式 4.4): \alpha \otimes B
        P_seed = torch.einsum('bk,knd->bnd', alpha, self.prompt_bank)  # (B, N_p, D_h)
        return P_seed, alpha

    # --------- 4.3.2: 基于伪查询特征的先验提示提炼 -------------------------------
    def distill(self, P_seed, P_tilde):
        """单层多头自注意力 + 前馈层的知识提炼 (论文式 4.5-4.7).

        Args:
            P_seed:  (B, N_p, D_h) 种子提示向量序列.
            P_tilde: (B, L_g, D_h) 伪查询投影特征 (由 PIN.pseudo_proj 产出, 共享通道).

        Returns:
            P_prior: (B, N_p, D_h) 提炼后的全局先验提示.
        """
        B, N_p, D = P_seed.shape
        L_g = P_tilde.size(1)
        assert L_g <= self.pos_pseudo.size(0), (
            f'pseudo query length {L_g} exceeds max_pseudo_len {self.pos_pseudo.size(0)}, '
            'please enlarge prompt_pool_cfg.max_pseudo_len')

        # 标量门控 ξ 调节伪查询初始注入强度 (论文 4.3.2)
        P_pseudo_in = P_tilde * self.gate_xi

        # 加可学习位置嵌入以区分两类 token 来源
        P_seed_pos = P_seed + self.pos_seed.unsqueeze(0)               # (B, N_p, D)
        P_pseudo_pos = P_pseudo_in + self.pos_pseudo[:L_g].unsqueeze(0)  # (B, L_g, D)

        # 拼接 Z_in (论文式 4.5)
        Z_in = torch.cat([P_seed_pos, P_pseudo_pos], dim=1)            # (B, N_p+L_g, D)

        # MHSA + 残差 (预归一化)
        Z_norm = self.norm1(Z_in)
        attn_out, _ = self.mhsa(Z_norm, Z_norm, Z_norm)
        H = attn_out + Z_in

        # FFN + 残差 (预归一化)
        H_norm = self.norm2(H)
        ffn_out = self.ffn(H_norm)
        Z_out = ffn_out + H                                            # 与公式 4.6 等价的标准块形式

        # 截取前 N_p 行作为最终 P_prior (公式 4.7)
        P_prior = Z_out[:, :N_p]                                       # (B, N_p, D)
        return P_prior

    # ----------------------------------------------------------------------------
    def forward(self, txt_last, query_msk, P_tilde=None, mode='train'):
        """
        Args:
            txt_last: (B, L, C_q) 真实查询最深层文本特征.
            query_msk: (B, L) 文本有效掩码.
            P_tilde: (B, L_g, D_h) PIN 投影后的伪查询特征. 推理阶段或消融关闭时可为 None.
            mode: 'train' / 'val' / 'test'.

        Returns:
            P_prior: (B, N_p, D_h) 全局先验提示.
            alpha:   (B, K_p) 软检索权重 (用于诊断/可视化).
        """
        P_seed, alpha = self.soft_retrieve(txt_last, query_msk)

        # 仅在训练阶段调用知识提炼; 推理阶段直接旁路 (论文 4.3.3 / 式 4.8)
        if self.use_distill and (mode == 'train') and (P_tilde is not None) and (P_tilde.numel() > 0):
            P_prior = self.distill(P_seed, P_tilde)
        else:
            P_prior = P_seed

        return P_prior, alpha

    # ---- 训练入口注册的梯度缩放钩子 (论文 4.4.3 末段; eta_p 默认 0.1) ----------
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
