import torch


def expand_mask(attn_mask: torch.Tensor, Np: int, dn_pad_size: int) -> torch.Tensor:
    """与 transformer_dn.py 中的扩展逻辑等价."""
    T = attn_mask.size(-1)
    aug = attn_mask.new_zeros(Np + T, Np + T)
    aug[Np:, Np:] = attn_mask
    if dn_pad_size and dn_pad_size > 0:
        aug[:Np, Np:Np + dn_pad_size] = True
        aug[Np:Np + dn_pad_size, :Np] = True
    return aug


def build_dn_mask(num_queries: int, scalar: int = 5, single_pad: int = 1) -> torch.Tensor:
    """构造与 prepare_for_dn 相同结构的 attn_mask."""
    pad_size = single_pad * scalar
    tgt_size = pad_size + num_queries
    mask = torch.zeros(tgt_size, tgt_size, dtype=torch.bool)
    # real queries 不能看 noisy
    mask[pad_size:, :pad_size] = True
    # reconstruct cannot see each other (不同组)
    for i in range(scalar):
        if i == 0:
            mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
        elif i == scalar - 1:
            mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
        else:
            mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
            mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
    return mask, pad_size


def main():
    Np = 2
    num_queries = 5
    base, pad_size = build_dn_mask(num_queries=num_queries, scalar=5, single_pad=1)
    T = base.size(-1)  # = pad_size + num_queries

    aug = expand_mask(base, Np=Np, dn_pad_size=pad_size)

    # 形状
    assert aug.shape == (Np + T, Np + T), aug.shape

    # 1) 原 DN 内部约束保留
    assert torch.equal(aug[Np:, Np:], base), 'inner DN block must remain identical'

    # 2) prefix <-> noisy 双向阻断
    assert aug[:Np, Np:Np + pad_size].all(), 'prefix must not attend noisy'
    assert aug[Np:Np + pad_size, :Np].all(), 'noisy must not attend prefix'

    # 3) prefix <-> real 双向可见
    assert (~aug[:Np, Np + pad_size:]).all(), 'prefix must attend real'
    assert (~aug[Np + pad_size:, :Np]).all(), 'real must attend prefix'

    # 4) prefix 内部互相可见
    assert (~aug[:Np, :Np]).all()

    print(f'OK | T = {T} (pad_size={pad_size} noisy + {num_queries} real); Np={Np}')
    print(f'aug.shape = {tuple(aug.shape)}')
    print('row layout: 0..Np = prefix, Np..Np+pad = noisy, Np+pad.. = real')

    # 可视化前 12x12 子矩阵 (True=block)
    sub = aug[:12, :12].int()
    print('first 12x12 mask (1=block):')
    for row in sub.tolist():
        print('  ' + ' '.join(str(x) for x in row))

    # dn_pad_size=0 时退化为均匀可见 (推理 / 无 DN 场景)
    aug0 = expand_mask(base, Np=Np, dn_pad_size=0)
    assert torch.equal(aug0[:Np, Np:], torch.zeros(Np, T, dtype=torch.bool))
    assert torch.equal(aug0[Np:, :Np], torch.zeros(T, Np, dtype=torch.bool))
    print('dn_pad_size=0 path: prefix freely sees everything (eval/no-DN). OK')


if __name__ == '__main__':
    main()
