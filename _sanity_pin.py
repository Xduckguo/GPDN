import os
import sys
_REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO)

import types  # noqa: E402

# 旁路掉 nncore.nn 仅用作 MODELS.register() 的依赖
_fake_nncore = types.ModuleType('nncore')
_fake_nn = types.ModuleType('nncore.nn')


class _FakeRegistry:
    def register(self, *a, **kw):
        def _wrap(cls):
            return cls
        return _wrap


_fake_nn.MODELS = _FakeRegistry()
sys.modules['nncore'] = _fake_nncore
sys.modules['nncore.nn'] = _fake_nn

import torch  # noqa: E402

# 直接按文件路径加载, 不走 models/__init__.py 以避免 nncore 依赖
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    'pin_module', os.path.join(_REPO, 'models', 'pin.py')
)
_pin_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pin_module)
PINNetwork = _pin_module.PINNetwork


def main():
    torch.manual_seed(0)
    B, K, T, L = 2, 4, 32, 22
    C_v, C_q, D_h = 1024, 768, 256
    L_g = 231  # = 3 * 77

    pin = PINNetwork(
        c_v=C_v, c_q_query=C_q, c_q_pseudo=C_q, d_h=D_h, n_heads=8, n_levels=K,
        mask_ratio=0.3, drop_path=0.1, gamma_init=1e-4,
        use_pq_fusion=True, use_mask_recon=True, use_contrast=True,
    )

    F_v = torch.randn(B, K, T, C_v, requires_grad=False)
    F_q = torch.randn(B, K, L, C_q)
    P = torch.randn(B, L_g, C_q)
    video_msk = torch.ones(B, T, dtype=torch.long)
    query_msk = torch.ones(B, L, dtype=torch.long)

    for mode in ['train', 'val']:
        F_out, loss_recon, v_emb, p_emb, p_tilde = pin(F_v, F_q, P, video_msk, query_msk, mode=mode)
        assert F_out.shape == (B, K, T, C_v), F_out.shape
        if mode == 'train':
            assert loss_recon.ndim == 0
            assert v_emb is not None and v_emb.shape == (B, D_h)
            assert p_emb is not None and p_emb.shape == (B, D_h)
            # 第四章 PromptPool 需要的 P_tilde 通道 (论文式 4.5)
            assert p_tilde is not None and p_tilde.shape == (B, L_g, D_h)
        else:
            assert v_emb is None and p_emb is None
        print(f'mode={mode:<5}  F_out={tuple(F_out.shape)}  L_recon={float(loss_recon):.4f}  '
              f'v_emb={tuple(v_emb.shape) if v_emb is not None else None}  '
              f'p_emb={tuple(p_emb.shape) if p_emb is not None else None}  '
              f'p_tilde={tuple(p_tilde.shape) if p_tilde is not None else None}')

    # 反向: 让 F_out 与 v_emb 一起参与 loss, 验证梯度流通
    F_out, loss_recon, v_emb, p_emb, _ = pin(F_v, F_q, P, video_msk, query_msk, mode='train')
    loss = F_out.mean() + loss_recon + (v_emb * p_emb).sum()
    loss.backward()
    has_grad = sum(int(p.grad is not None and p.grad.abs().sum() > 0) for p in pin.parameters())
    total = sum(1 for _ in pin.parameters())
    print(f'param tensors with non-zero grad: {has_grad}/{total}')

    # 梯度缩放钩子: 在反向前比对
    g1_list = [p.grad.detach().clone() for p in pin.parameters() if p.grad is not None]
    g1 = sum(g.abs().mean().item() for g in g1_list) / max(len(g1_list), 1)

    torch.manual_seed(0)
    pin2 = PINNetwork(c_v=C_v, c_q_query=C_q, c_q_pseudo=C_q, d_h=D_h, n_heads=8, n_levels=K)
    pin2.register_grad_scale_hook(eta=0.1)
    F_out2, lr2, v2, p2, _ = pin2(F_v, F_q, P, video_msk, query_msk, mode='train')
    (F_out2.mean() + lr2 + (v2 * p2).sum()).backward()
    g2_list = [p.grad.detach().clone() for p in pin2.parameters() if p.grad is not None]
    g2 = sum(g.abs().mean().item() for g in g2_list) / max(len(g2_list), 1)
    print(f'mean grad without eta = {g1:.6e}; with eta=0.1 => {g2:.6e} (ratio = {g2/g1:.4f}, expected ~0.1)')

    # 消融开关
    for cfg in [
        dict(use_pq_fusion=False),
        dict(use_mask_recon=False, mask_ratio=0.0),
        dict(use_contrast=False),
        dict(use_pq_fusion=False, use_mask_recon=False, use_contrast=False, mask_ratio=0.0),
    ]:
        m = PINNetwork(c_v=C_v, c_q_query=C_q, c_q_pseudo=C_q, d_h=D_h, n_heads=8, n_levels=K, **cfg)
        Fo, lr, ve, pe, _ = m(F_v, F_q, P, video_msk, query_msk, mode='train')
        print(f'ablate {cfg} => F_out={tuple(Fo.shape)}  L_recon={float(lr):.4f}  '
              f'contrast={(ve is not None)}')
    print('OK')


if __name__ == '__main__':
    main()
