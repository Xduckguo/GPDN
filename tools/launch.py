# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.

import argparse
import os
import sys
from datetime import timedelta

# torchrun / 从 tools/ 入口启动时，sys.path 未必包含仓库根目录，否则无法 import models
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
# setup.py 中扩展名为 roi_align.Align1D，需能把 models/ops/roi_align 当作顶层包 roi_align 解析
_OPS_ROOT = os.path.join(_REPO_ROOT, 'models', 'ops')
if _OPS_ROOT not in sys.path:
    sys.path.insert(0, _OPS_ROOT)

import torch
import nncore

from nncore.engine import Engine, comm, set_random_seed
from nncore.nn import build_model

import models  # noqa: F401 — register R2Tuning / losses in MODELS before build_model

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='config file')
    parser.add_argument('--checkpoint', help='load a checkpoint')
    parser.add_argument('--resume', help='resume from a checkpoint')
    parser.add_argument(
        '--work_dir',
        help='Base directory for logs/checkpoints (default: <repo>/model_results). '
        'Final path is <work_dir>/<exp_name>. Override with env SDST_MODEL_RESULTS.')
    parser.add_argument('--eval', help='evaluation mode', action='store_true')
    parser.add_argument('--dump', help='dump inference outputs', action='store_true')
    parser.add_argument('--seed', help='random seed', type=int, default=12345)
    parser.add_argument('--amp', help='amp data type', type=str, default='fp16')
    parser.add_argument('--debug', help='debug mode', action='store_true')
    parser.add_argument(
        '--launcher',
        help="分布式启动器: nncore 仅支持 'torch'（torchrun 时用）、'slurm' 或省略。'pytorch' 会自动映射为 'torch'。")
    parser.add_argument('--exp_name', default='debug')
    args = parser.parse_args()
    return args

def set_random_seed(seed, deterministic=False):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU
    torch.utils.deterministic.fill_uninitialized_memory  = True
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    os.environ["PYTHONHASHSEED"] = str(seed)

    return seed


def main():
    args = parse_args()
    cfg = nncore.Config.from_file(args.config)

    # nncore.comm.init_dist 仅接受 'torch' | 'slurm' | None（见 nncore/engine/comm.py）
    if args.launcher in ('pytorch', 'PyTorch', 'PYTORCH'):
        args.launcher = 'torch'

    launcher = comm.init_dist(launcher=args.launcher, timeout=timedelta(hours=1))

    # Logs & checkpoints: Docker used /SDST/model_results; bare metal uses ./model_results
    _default_base = os.path.join(_REPO_ROOT, 'model_results')
    _base = (
        args.work_dir
        or os.environ.get('SDST_MODEL_RESULTS')
        or _default_base)
    working_dir = os.path.join(_base, args.exp_name)
    os.makedirs(working_dir, exist_ok=True)

    if comm.is_main_process() and not args.eval and not args.dump:
        work_dir = working_dir
        time_stp = nncore.get_timestamp()
        log_file = nncore.join(work_dir, '{}.log'.format(time_stp))
    else:
        log_file = work_dir = None
    
    logger = nncore.get_logger(log_file=log_file)
    logger.info(f'Environment info:\n{nncore.collect_env_info()}')
    logger.info(f'Launcher: {launcher}')
    logger.info(f'Config: {cfg.text}')
    
    seed = args.seed if args.seed is not None else cfg.get('seed')
    set_random_seed(seed, deterministic=True)
    logger.info(f'Using random seed: {seed}')

    # 分布式时用 nncore 的 NNDistributedDataParallel，并开启 find_unused_parameters：
    # DropPath 等会使某些迭代中部分子模块不参与 loss；否则 DDP 会报 reduction 未完成。
    # 勿在外层再包一层 Torch DDP，否则 Engine 内 build_model 仍会再包一层，易冲突。
    if launcher:
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        model = build_model(
            cfg.model,
            dist=True,
            dp_cfg=dict(find_unused_parameters=True),
        )
        model = model.to(torch.device('cuda', local_rank))
    else:
        model = build_model(cfg.model)
        # 单进程 eval/dump 时 nncore 不会自动把模型搬到 GPU；Align1D 等算子必须在 CUDA 上。
        if torch.cuda.is_available():
            _dev = torch.device('cuda', torch.cuda.current_device())
            model = model.to(_dev)
            logger.info(f'Single-process mode: model on {_dev} (use torchrun + --launcher torch for multi-GPU).')
    if model is None:
        raise RuntimeError(
            'build_model returned None — custom modules may be unregistered. '
            'Ensure `import models` runs before build_model (see launch.py).')
    _arch = model.module if hasattr(model, 'module') else model
    logger.info(f'Model architecture:\n{_arch}')

    # 为 PIN/PQ-Prompt 新模块注册梯度缩放 hook，实现独立有效学习率
    # pin_lr_scale 可在 config 顶层设置，默认 0.1（PIN 有效 LR = base_lr × scale）
    if hasattr(_arch, 'apply_pin_lr_scale'):
        _pin_lr_scale = float(cfg.get('pin_lr_scale', 0.1))
        _arch.apply_pin_lr_scale(_pin_lr_scale)
        logger.info(f'PIN/PQ modules gradient scale: {_pin_lr_scale} '
                    f'(effective LR = base_lr × {_pin_lr_scale})')

    # 全局先验提示池 (论文第四章) 同样使用独立梯度缩放, 默认 eta_p = 0.1 (论文表 4.1)
    if hasattr(_arch, 'apply_prompt_pool_lr_scale'):
        _pp_lr_scale = float(cfg.get('prompt_pool_lr_scale', 0.1))
        n_hook = _arch.apply_prompt_pool_lr_scale(_pp_lr_scale)
        if n_hook > 0:
            logger.info(f'PromptPool modules gradient scale: {_pp_lr_scale} '
                        f'(effective LR = base_lr × {_pp_lr_scale}); '
                        f'hooks registered on {n_hook} params')

    params = []
    logger.info('Learnable Parameters:')
    for name, param in model.named_parameters():
        if param.requires_grad:
            logger.info(f'{name} - {param.shape}')
            params.append(param)
    
    train_params = sum(p.numel() for p in params)
    total_params = sum(p.numel() for p in model.parameters())
    
    ratio = round(train_params / total_params * 100, 3)
    param = round(train_params / 1024 / 1024, 3)
    logger.info(f'Learnable Parameters: {param}M ({ratio}%)')

    if not args.eval and not args.dump:
        world_size = comm.get_world_size()
        per_gpu_bs = int(cfg.data.train.loader.batch_size / world_size)
        cfg.data.train.loader.batch_size = per_gpu_bs
        logger.info(f'Auto Scale Batch Size: {world_size} GPU(s) * {per_gpu_bs} Samples')

    if args.dump:
        cfg.stages.validation.dump_template = 'hl_{}_submission.jsonl'
        args.eval = 'both'

    engine = Engine(
        model,
        cfg.data,
        stages=cfg.stages,
        hooks=cfg.hooks,
        work_dir=work_dir,
        seed=seed,
        logger=logger,
        amp=args.amp,
        debug=args.debug)
    
    if checkpoint := args.checkpoint:
        engine.load_checkpoint(checkpoint)
    elif checkpoint := args.resume:
        engine.resume(checkpoint)
    
    engine.launch(eval=args.eval)
    

if __name__ == '__main__':
    main()
