import os
import sys
import types
import importlib.util

_REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO)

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

_spec = importlib.util.spec_from_file_location(
    'prompt_pool_module', os.path.join(_REPO, 'models', 'prompt_pool.py')
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
PromptPool = _mod.PromptPool


def main():
    torch.manual_seed(0)
    # 与第四章表 4.1 (Charades-STA) 对齐: K_p=8, N_p=2, tau=1.0, dropout=0.1, eta=0.1
    B, L, C_q, D_h, L_g = 2, 22, 1024, 256, 231
    K_p, N_p = 8, 2

    pp = PromptPool(c_q=C_q, d_h=D_h, K_p=K_p, N_p=N_p,
                    tau_p=1.0, distill_dropout=0.1,
                    max_pseudo_len=L_g, gate_init=0.0,
                    use_retrieval=True, use_distill=True)

    txt_last = torch.randn(B, L, C_q)
    query_msk = torch.ones(B, L, dtype=torch.long)
    P_tilde = torch.randn(B, L_g, D_h)

    # 训练模式: 提炼分支启用
    P_prior, alpha = pp(txt_last, query_msk, P_tilde=P_tilde, mode='train')
    assert P_prior.shape == (B, N_p, D_h), P_prior.shape
    assert alpha.shape == (B, K_p), alpha.shape
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(B), atol=1e-5), 'alpha must sum to 1'
    print(f'[train] P_prior={tuple(P_prior.shape)}  alpha={tuple(alpha.shape)}  '
          f'alpha[0]={[round(x, 3) for x in alpha[0].tolist()]}')

    # 推理模式: 旁路提炼; P_tilde 即使提供也不参与
    P_prior_inf, _ = pp(txt_last, query_msk, P_tilde=P_tilde, mode='val')
    assert P_prior_inf.shape == (B, N_p, D_h)
    print(f'[val]   P_prior={tuple(P_prior_inf.shape)}')

    # 反向传播: 让 P_prior 参与下游损失, 验证梯度流通
    P_prior, alpha = pp(txt_last, query_msk, P_tilde=P_tilde, mode='train')
    loss = P_prior.pow(2).mean() + alpha.log().mean()
    loss.backward()
    has_grad = sum(int(p.grad is not None and p.grad.abs().sum() > 0) for p in pp.parameters())
    total = sum(1 for _ in pp.parameters())
    print(f'params with non-zero grad: {has_grad}/{total}')

    # 梯度缩放钩子 (论文表 4.1: eta_p = 0.1)
    g1_list = [p.grad.detach().clone() for p in pp.parameters() if p.grad is not None]
    g1 = sum(g.abs().mean().item() for g in g1_list) / max(len(g1_list), 1)

    torch.manual_seed(0)
    pp2 = PromptPool(c_q=C_q, d_h=D_h, K_p=K_p, N_p=N_p,
                     max_pseudo_len=L_g)
    pp2.register_grad_scale_hook(eta=0.1)
    P_prior2, alpha2 = pp2(txt_last, query_msk, P_tilde=P_tilde, mode='train')
    (P_prior2.pow(2).mean() + alpha2.log().mean()).backward()
    g2_list = [p.grad.detach().clone() for p in pp2.parameters() if p.grad is not None]
    g2 = sum(g.abs().mean().item() for g in g2_list) / max(len(g2_list), 1)
    print(f'mean grad without eta = {g1:.6e}; with eta=0.1 => {g2:.6e} '
          f'(ratio = {g2/g1:.4f}, expected ~0.1)')

    # 子组件消融 (论文表 4.6)
    for cfg in [
        dict(use_retrieval=False),                     # 提示池检索 ×
        dict(use_distill=False),                       # 知识提炼 ×
        dict(use_retrieval=False, use_distill=False),  # 二者皆 ×
    ]:
        m = PromptPool(c_q=C_q, d_h=D_h, K_p=K_p, N_p=N_p, max_pseudo_len=L_g, **cfg)
        Pp, al = m(txt_last, query_msk, P_tilde=P_tilde, mode='train')
        uniform = abs(al[0, 0].item() - 1.0 / K_p) < 1e-5
        print(f'ablate {cfg} => P_prior={tuple(Pp.shape)}, '
              f'alpha_uniform={uniform}')
    print('OK')


if __name__ == '__main__':
    main()
