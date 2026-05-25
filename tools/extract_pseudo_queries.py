"""
离线伪查询特征生成
=====================================
【功能流程】
  1. 读取数据集标注文件（.jsonl / .json），获取 qid、GT Query、vid
  2. 用 decord.VideoReader 直接从 .mp4 文件内存抽帧（不写磁盘）
  3. 调用 InternVL2 多卡推理，为每一帧生成自然语言伪查询描述
  4. 用 CLIP 文本编码器计算伪查询与 GT Query 的余弦相似度，取 Top-K
  5. 将 Top-K 条文本的完整 token 序列特征 P ∈ R^{Lg × D} 保存为 {qid}.pt

【输出 .pt 文件字段】
  {
      'pseudo_query_feats': Tensor[Lg, D],   # Lg = top_k * 77（CLIP context_length）
                                              # D = 768（ViT-L/14）或 512（ViT-B/32）
      'pseudo_query_texts': List[str],        # top_k 条伪查询文本，方便调试
      'gt_query':           str,              # 原始 GT Query
      'qid':                Any,              # 样本 ID
      'vid':                str,              # 视频文件名（不含扩展名）
  }

【依赖库】
  pip install torch torchvision
  pip install transformers>=4.37.0    # InternVL2
  pip install decord                  # 内存抽帧（必需；未装则无法生成任何 .pt）
  pip install git+https://github.com/openai/CLIP.git
  pip install Pillow tqdm
  pip install spacy && python -m spacy download en_core_web_sm   # 物体词 token 掩码（无则退化为「全部内容词」）

【典型调用命令（服务器）】
  python tools/extract_pseudo_queries.py \
      --label_path  /xdy/SDST/data/charades/annotations/charades_train.jsonl \
      --video_dir   /xdy/SDST/data/charades/videos \
      --output_dir  /xdy/SDST/data/charades/pseudo_query_feats \
      --dataset     charades \
      --internvl_path /xdy/models/InternVL2-8B \
      --num_frames  8 \
      --top_k       3 \
      --clip_arch   ViT-L/14
"""

import argparse
import json
import os
import re
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
import transformers.modeling_utils as hf_modeling_utils
from transformers import PreTrainedModel

# ---------------------------------------------------------------------------
# ① Few-Shot Prompt 配置区
#    目标：让模型输出极简第三人称动宾短语，严格控制在 15 词以内
#    不同数据集场景差异较大，分别定制 Prompt 可显著提升描述质量
# ---------------------------------------------------------------------------

FEW_SHOT_PROMPTS = {
    # Charades-STA：室内日常活动，动作明确，聚焦人物行为
    "charades": (
        "Describe in one third-person English sentence what action the person is performing and which object(s) they are directly interacting with in this frame. Use only clearly visible details. Do not infer intentions or unseen events."
    ),

    # QVHighlights：新闻 / vlog 场景多样，需要更通用的事件描述
    "qvhighlights": (
        "Describe in one third-person English sentence the most salient activity visible in this frame. If identifiable, mention the main actor and the core action. Use only clearly visible details. Do not infer off-screen context."
    ),

}

# 未匹配到数据集时的通用回退 Prompt
DEFAULT_FEW_SHOT_PROMPT = (
    "Describe the main action of the person in this image in one short sentence "
    "using third-person perspective. Be concise, under 15 words.\n"
    "Now describe this image:"
)

# ---------------------------------------------------------------------------
# ② 视频内存抽帧模块（decord）
#    直接从 .mp4 文件均匀采样，不落盘，处理完自动释放内存
# ---------------------------------------------------------------------------

def sample_frames_from_video(
    video_path: str,
    num_frames: int,
) -> list:
    """
    使用 decord.VideoReader 在内存中均匀采样视频帧。

    decord 默认输出 numpy.ndarray，格式为 (H, W, 3) uint8 RGB，
    此处统一转为 PIL.Image.RGB 供 InternVL 使用。

    Args:
        video_path:  .mp4 文件绝对路径
        num_frames:  目标采样帧数 F

    Returns:
        List[PIL.Image.Image]，长度为 min(F, 视频总帧数)

    Raises:
        RuntimeError / Exception：由调用方用 try-except 捕获，
        遇到损坏视频时打印 Warning 并跳过，不终止整个脚本。
    """
    # 延迟导入，避免在 decord 未安装的环境下直接报错
    import decord

    # ---- 核心：此处的 try-except 由调用方负责 ----
    # （函数内部不捕获，以便调用方拿到具体异常信息后打印 warning）
    vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
    total_frames = len(vr)

    if total_frames == 0:
        raise ValueError(f"视频帧数为 0：{video_path}")

    # 均匀采样索引（首尾均覆盖）
    if total_frames <= num_frames:
        indices = list(range(total_frames))
    else:
        # linspace 确保首尾都被采到，感知覆盖更均匀
        indices = [
            int(round(i * (total_frames - 1) / (num_frames - 1)))
            for i in range(num_frames)
        ]

    # decord 批量解码指定帧，返回 numpy ndarray: (F, H, W, 3) uint8
    frames_np = vr.get_batch(indices).asnumpy()   # shape: [F, H, W, 3]

    # 转为 PIL Image 列表（InternVL 要求 PIL.Image 输入）
    pil_images = [Image.fromarray(frame_np, mode="RGB") for frame_np in frames_np]

    # 显式释放 VideoReader，立即归还内存
    del vr

    return pil_images


# ---------------------------------------------------------------------------
# ③ InternVL2 多卡加载与推理模块
#    device_map="auto" 自动将模型层分布到全部可用 GPU
# ---------------------------------------------------------------------------

def load_internvl_model(model_path: str, device: str = "cuda:0"):
    """
    加载 InternVL2 模型并显式放到指定设备。
    这里禁用 meta/auto device_map 路径，避免部分自定义模型在初始化时
    调用 Tensor.item() 触发 "meta tensors" 相关报错。
    精度使用 bfloat16，兼顾速度与精度。

    Args:
        model_path: InternVL2 模型权重目录（本地路径或 HuggingFace model id）

    Returns:
        (model, tokenizer)
    """
    print(f"[InternVL] 正在加载模型：{model_path}")
    print(f"[InternVL] 目标设备：{device}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False,
    )
    # 某些环境会全局启用 torch 默认设备/dispatch 逻辑，导致权重初始化落到 meta tensor。
    # 这里显式设置默认设备 + from_pretrained 设备上下文，强制在真实设备上构建模型。
    old_default_device = None
    if hasattr(torch, "get_default_device"):
        try:
            old_default_device = torch.get_default_device()
        except Exception:
            old_default_device = None
    if hasattr(torch, "set_default_device"):
        try:
            torch.set_default_device(device)
        except Exception:
            pass

    original_torch_linspace = torch.linspace
    def safe_linspace(*args, **kwargs):
        out = original_torch_linspace(*args, **kwargs)
        if isinstance(out, torch.Tensor) and out.device.type == "meta":
            return out.to(device)
        return out
    torch.linspace = safe_linspace
    original_caching_allocator_warmup = getattr(hf_modeling_utils, "caching_allocator_warmup", None)
    if original_caching_allocator_warmup is not None:
        hf_modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None
    original_all_tied_weights_keys_attr = getattr(PreTrainedModel, "all_tied_weights_keys", None)
    had_all_tied_weights_keys_attr = hasattr(PreTrainedModel, "all_tied_weights_keys")

    def _get_all_tied_weights_keys(self):
        keys = getattr(self, "_tied_weights_keys", None)
        if isinstance(keys, dict):
            return keys
        if isinstance(keys, (list, tuple, set)):
            return {k: True for k in keys}
        return {}

    PreTrainedModel.all_tied_weights_keys = property(_get_all_tied_weights_keys)

    try:
        with torch.device(device):
            model = AutoModel.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=False,  # 禁用 meta 初始化路径，避免 Tensor.item() on meta tensor
                trust_remote_code=True,
            )
    finally:
        torch.linspace = original_torch_linspace
        if original_caching_allocator_warmup is not None:
            hf_modeling_utils.caching_allocator_warmup = original_caching_allocator_warmup
        if had_all_tied_weights_keys_attr:
            PreTrainedModel.all_tied_weights_keys = original_all_tied_weights_keys_attr
        else:
            try:
                delattr(PreTrainedModel, "all_tied_weights_keys")
            except Exception:
                pass
        if old_default_device is not None and hasattr(torch, "set_default_device"):
            try:
                torch.set_default_device(old_default_device)
            except Exception:
                pass

    # 兼容较新 transformers：部分远程模型代码仅提供 _tied_weights_keys，
    # 但加载流程会访问 all_tied_weights_keys。
    if not hasattr(model, "all_tied_weights_keys"):
        tied_keys = getattr(model, "_tied_weights_keys", None)
        if isinstance(tied_keys, (list, tuple, set)):
            model.all_tied_weights_keys = {k: True for k in tied_keys}
        elif isinstance(tied_keys, dict):
            model.all_tied_weights_keys = tied_keys
        else:
            model.all_tied_weights_keys = {}

    model = model.to(device).eval()

    print("[InternVL] 模型加载完成")

    return model, tokenizer


def internvl_caption_single_image(
    model,
    tokenizer,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int = 64,
) -> str:
    """
    对单张 PIL Image 进行图像描述生成（Image Captioning）。

    InternVL2 官方预处理：448×448，ImageNet 归一化（非 CLIP 归一化）。
    推理时使用 do_sample=False（贪心解码），保证输出稳定可复现。

    Args:
        model:          已加载的 InternVL2 模型
        tokenizer:      对应的 tokenizer
        image:          PIL.Image 对象（RGB）
        prompt:         Few-Shot Prompt 文本
        max_new_tokens: 生成文本的最大 token 数（建议 64，描述越短越好）

    Returns:
        清理后的描述字符串
    """
    from torchvision import transforms as T_vis

    # InternVL2 官方预处理参数（与 CLIP 预处理不同，不要混用）
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)
    transform = T_vis.Compose([
        T_vis.Resize((448, 448), interpolation=T_vis.InterpolationMode.BICUBIC),
        T_vis.ToTensor(),
        T_vis.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # 将 PIL Image 转换为模型输入张量
    # unsqueeze(0) → batch 维度：[1, 3, 448, 448]
    # model.device 在 device_map="auto" 下指向主卡（通常 cuda:0）
    pixel_values = transform(image.convert("RGB")).unsqueeze(0).to(
        dtype=torch.bfloat16,
        device=model.device,
    )

    generation_config = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,   # 贪心解码，输出稳定
    )

    # InternVL2 的 chat 接口，传入图像张量 + 文本 prompt
    response = model.chat(
        tokenizer=tokenizer,
        pixel_values=pixel_values,
        question=prompt,
        generation_config=generation_config,
        verbose=False,
    )

    # 后处理：去除多余空白及可能出现的 "Answer:" 前缀
    response = response.strip()
    response = re.sub(r"^(Answer:|Response:)\s*", "", response, flags=re.IGNORECASE)
    return response


# ---------------------------------------------------------------------------
# ④ CLIP 文本编码工具
# ---------------------------------------------------------------------------

@torch.no_grad()
def clip_encode_texts_pooled(
    clip_model,
    texts: list,
    device: str,
    batch_size: int = 64,
) -> torch.Tensor:
    """
    CLIP 文本编码：返回 pooled 特征（EOS token 经 projection 后的向量），用于相似度计算。

    输出维度：
        ViT-L/14  → D = 768（projection 后）
        ViT-B/32  → D = 512

    Args:
        clip_model: 已加载的 CLIP 模型
        texts:      文本列表，长度 N
        device:     目标设备
        batch_size: 批处理大小

    Returns:
        Tensor[N, D]，L2 归一化后的 pooled 文本特征
    """
    all_feats = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        tokens = clip.tokenize(batch, truncate=True).to(device)
        feats = clip_model.encode_text(tokens)          # [B, D]
        feats = F.normalize(feats.float(), dim=-1)
        all_feats.append(feats.cpu())
    return torch.cat(all_feats, dim=0)                  # [N, D]


@torch.no_grad()
def clip_encode_texts_full(
    clip_model,
    texts: list,
    device: str,
) -> torch.Tensor:
    """
    CLIP 文本编码：返回完整 token 序列特征，用于最终保存的伪查询特征 P。

    维度说明：
        输入  texts: List[str]，长度 K（= top_k）
        token 序列  → [K, 77]（CLIP 固定 context_length = 77）
        transformer 输出 → [K, 77, D_token]
            ViT-L/14 → D_token = 768（transformer 内部维度）
            ViT-B/32 → D_token = 512
        拼接后输出  → [Lg, D_token]，Lg = K * 77

    与 pooled 特征的区别：
        pooled: 只取 EOS 位置后接 text_projection，得到跨模态对齐向量
        full:   保留所有 77 个 token 的上下文特征，提供更丰富的语义信息
        本脚本保存 full 特征，方便下游模型做 cross-attention

    Args:
        clip_model: 已加载的 CLIP 模型
        texts:      top_k 条伪查询文本

    Returns:
        Tensor[Lg, D_token]，未经 projection 的逐 token 特征（float32，在 CPU 上）
    """
    tokens = clip.tokenize(texts, truncate=True).to(device)  # [K, 77]

    # 逐步复现 CLIP text transformer 的前向过程，取最终 ln_final 之后的 token 特征
    x = clip_model.token_embedding(tokens).type(clip_model.dtype)       # [K, 77, D_token]
    x = x + clip_model.positional_embedding.type(clip_model.dtype)      # [K, 77, D_token]
    x = x.permute(1, 0, 2)                                              # [77, K, D_token]
    x = clip_model.transformer(x)                                        # [77, K, D_token]
    x = x.permute(1, 0, 2)                                              # [K, 77, D_token]
    x = clip_model.ln_final(x).float()                                  # [K, 77, D_token]

    # 将 K 条文本的 token 序列拼接为单一序列
    # 最终形状：[Lg, D_token]，Lg = K * 77
    feat = x.reshape(-1, x.size(-1))                                    # [Lg, D_token]
    return feat.cpu()


def _clip_context_length() -> int:
    """OpenAI CLIP 固定上下文长度（与 clip.tokenize 一致）。"""
    t = clip.tokenize(["x"], truncate=True)
    return int(t.shape[-1])


def _word_clip_token_spans_whitespace(sentence: str, context_length: int) -> list[tuple[int, int]]:
    """每个 whitespace 分词对应 CLIP 行向量中的半开区间 [start, end)，不含 EOT。"""
    enc = clip.clip._tokenizer.encoder
    eot_id = enc["<|endoftext|>"]
    words = sentence.split()
    if not words:
        return []
    prev_t = clip.tokenize([""], truncate=True)[0]
    ranges: list[tuple[int, int]] = []
    prev_str = ""
    for word in words:
        cur_str = word if not prev_str else f"{prev_str} {word}"
        t_cur = clip.tokenize([cur_str], truncate=True)[0]
        j = 0
        while j < context_length and int(prev_t[j]) == int(t_cur[j]):
            j += 1
        eot = context_length
        for k in range(context_length):
            if int(t_cur[k]) == eot_id:
                eot = k
                break
        ranges.append((j, eot))
        prev_t = t_cur
        prev_str = cur_str
    return ranges


def build_pseudo_query_object_mask(
    topk_texts: list[str],
    *,
    context_length: int | None = None,
) -> torch.Tensor:
    """物体词（spaCy NOUN/PROPN）在拼接伪查询序列中的 CLIP token 位置标 1，其余 0。

    无 spaCy 或模型未下载时，退化为「所有分词对应的 CLIP token」均标 1（仍排除未覆盖的 padding 维由下游 pq_msk 处理）。
    """
    if context_length is None:
        context_length = _clip_context_length()
    Lg = len(topk_texts) * context_length
    mask = torch.zeros(Lg, dtype=torch.float32)
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
    except Exception:
        nlp = None

    import string

    punct = string.punctuation

    for seg, text in enumerate(topk_texts):
        off = seg * context_length
        words = text.split()
        if not words:
            continue
        spans = _word_clip_token_spans_whitespace(text, context_length)
        if len(spans) != len(words):
            # 极端情况下分词与 CLIP 增量不一致时，整段标为可掩码内容词
            for s, e in spans:
                if e > s:
                    mask[off + s : off + e] = 1.0
            continue
        seg_any = False
        if nlp is not None:
            for wi, word in enumerate(words):
                cw = word.strip(punct)
                if not cw:
                    continue
                doc = nlp(cw)
                is_obj = any(tok.pos_ in ("NOUN", "PROPN") for tok in doc)
                if not is_obj:
                    continue
                s, e = spans[wi]
                if e > s:
                    mask[off + s : off + e] = 1.0
                    seg_any = True
            if not seg_any:
                for s, e in spans:
                    if e > s:
                        mask[off + s : off + e] = 1.0
        else:
            for s, e in spans:
                if e > s:
                    mask[off + s : off + e] = 1.0
    return mask


# ---------------------------------------------------------------------------
# ⑤ 单条样本处理逻辑
# ---------------------------------------------------------------------------

def process_one_sample(
    qid,
    gt_query: str,
    vid: str,
    video_dir: str,
    output_dir: str,
    internvl_model,
    internvl_tokenizer,
    clip_model,
    clip_device: str,
    few_shot_prompt: str,
    num_frames: int,
    top_k: int,
):
    """
    处理单条 (qid, gt_query, vid) 样本，生成并保存伪查询特征。

    断点续跑：若 {qid}.pt 已存在则直接 return，无需重复计算。
    容错机制：decord 读取、InternVL 推理均有 try-except 保护。

    Args:
        qid:               样本唯一 ID
        gt_query:          真实查询文本（GT Query）
        vid:               视频文件名（不含扩展名，如 "0A8CF"）
        video_dir:         存放 .mp4 文件的根目录
        output_dir:        特征输出目录
        internvl_model:    已加载的 InternVL2 模型
        internvl_tokenizer: 对应的 tokenizer
        clip_model:        已加载的 CLIP 模型
        clip_device:       CLIP 所在设备字符串，如 "cuda:0"
        few_shot_prompt:   当前数据集对应的 Few-Shot Prompt
        num_frames:        每个视频均匀采样的帧数 F
        top_k:             保留的 Top-K 条伪查询
    """
    out_path = os.path.join(output_dir, f"{qid}.pt")
    if os.path.exists(out_path):
        return  # 已处理，断点续跑直接跳过

    # ---- 1. 定位 .mp4 文件 ----
    # 兼容两种情况：vid 本身带 .mp4 后缀 / 不带
    video_file = os.path.join(video_dir, vid if vid.endswith(".mp4") else f"{vid}.mp4")
    if not os.path.isfile(video_file):
        print(f"[WARN] 视频文件不存在，跳过：{video_file}")
        return

    # ---- 2. 内存抽帧（decord） ----
    # try-except 捕获损坏视频，打印 Warning 后 continue，绝不终止整个脚本
    try:
        frames = sample_frames_from_video(video_file, num_frames)
    except Exception as e:
        print(f"[WARN] decord 读取失败（qid={qid}, vid={vid}）：{e}")
        return

    # ---- 3. InternVL2 逐帧生成候选伪查询文本 ----
    candidate_texts = []
    for frame_idx, img in enumerate(frames):
        try:
            text = internvl_caption_single_image(
                internvl_model, internvl_tokenizer, img, few_shot_prompt
            )
            if text:
                candidate_texts.append(text)
        except Exception as e:
            print(f"[WARN] InternVL 推理失败（qid={qid}, frame={frame_idx}）：{e}")

    # 释放帧列表，立即归还内存
    del frames

    if len(candidate_texts) == 0:
        print(f"[WARN] 未生成任何伪查询文本，跳过 qid={qid}")
        return

    # ---- 4. CLIP 计算余弦相似度，筛选 Top-K ----
    # 将 GT Query 与所有候选文本一起编码，利用矩阵运算批量计算相似度
    all_texts   = [gt_query] + candidate_texts
    pooled_feats = clip_encode_texts_pooled(
        clip_model, all_texts, clip_device
    )  # [1+F, D]，已 L2 归一化

    gt_feat   = pooled_feats[0:1]   # [1, D]
    cand_feat = pooled_feats[1:]    # [F, D]

    # 余弦相似度（向量已归一化，直接做点积即可）
    sim_scores = (cand_feat @ gt_feat.T).squeeze(-1)   # [F]

    k = min(top_k, len(candidate_texts))
    topk_indices = sim_scores.topk(k).indices.tolist()
    topk_texts   = [candidate_texts[i] for i in topk_indices]

    # ---- 5. CLIP 提取完整 token 序列特征 P ∈ R^{Lg × D} ----
    pseudo_query_feats = clip_encode_texts_full(
        clip_model, topk_texts, clip_device
    )  # [Lg, D_token]，Lg = k * 77

    pseudo_query_object_mask = build_pseudo_query_object_mask(topk_texts)

    # ---- 6. 保存为 {qid}.pt ----
    torch.save(
        {
            "pseudo_query_feats": pseudo_query_feats,  # Tensor[Lg, D_token]
            "pseudo_query_object_mask": pseudo_query_object_mask,  # Tensor[Lg], 1=物体词 token
            "pseudo_query_texts": topk_texts,          # List[str]，便于调试
            "gt_query":           gt_query,
            "qid":                qid,
            "vid":                vid,
        },
        out_path,
    )


# ---------------------------------------------------------------------------
# ⑥ 标注文件解析
# ---------------------------------------------------------------------------

def load_annotations(label_path: str) -> list:
    """
    加载 VTG 数据集标注文件，支持 .jsonl（每行一个 JSON 对象）和 .json（整体列表）。

    兼容字段名：
        视频 ID  → "vid" / "video_id" / "video_name"
        查询文本 → "query" / "sentence" / "description"
        样本 ID  → "qid"
    """
    annos = []
    if label_path.endswith(".jsonl"):
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    annos.append(json.loads(line))
    else:
        with open(label_path, "r", encoding="utf-8") as f:
            annos = json.load(f)
    return annos


def normalize_anno(anno: dict) -> tuple:
    """
    从标注字典中提取 (qid, gt_query, vid)，兼容各数据集的字段命名差异。

    Returns:
        (qid, gt_query, vid)，任意字段缺失则对应值为 None / ""
    """
    qid = anno.get("qid")

    gt_query = (
        anno.get("query")
        or anno.get("sentence")
        or anno.get("description")
        or ""
    )

    vid = (
        anno.get("vid")
        or anno.get("video_id")
        or anno.get("video_name")
        or ""
    )

    return qid, gt_query, vid


# ---------------------------------------------------------------------------
# ⑦ 命令行参数
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="离线提取视频伪查询特征（Phase 1 / decord 内存抽帧版）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--label_path", type=str, required=True,
        help="标注文件路径（.jsonl 或 .json）"
    )
    parser.add_argument(
        "--video_dir", type=str, required=True,
        help="存放 .mp4 视频文件的根目录（每个文件命名为 {vid}.mp4）"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="伪查询特征输出目录，每个 qid 生成一个 {qid}.pt"
    )
    parser.add_argument(
        "--dataset", type=str, default="charades",
        choices=["charades", "qvhighlights", "tacos", "activitynet"],
        help="数据集名称，用于选择 Few-Shot Prompt"
    )
    parser.add_argument(
        "--internvl_path", type=str, required=True,
        help="InternVL2 模型权重目录（本地路径或 HuggingFace model id）"
    )
    parser.add_argument(
        "--clip_arch", type=str, default="ViT-L/14",
        choices=["ViT-B/32", "ViT-B/16", "ViT-L/14", "ViT-L/14@336px"],
        help="CLIP 架构，需与下游 SDST 模型保持一致"
    )
    parser.add_argument(
        "--num_frames", type=int, default=8,
        help="每个视频均匀采样的帧数 F（同时也是候选伪查询数量上限）"
    )
    parser.add_argument(
        "--top_k", type=int, default=3,
        help="保留与 GT Query 余弦相似度最高的 Top-K 条伪查询（论文默认 K=3）"
    )
    parser.add_argument(
        "--clip_device", type=str, default="cuda:0",
        help="CLIP 模型所在设备（建议独占一张卡，与 InternVL 的主卡错开）"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="CLIP 文本编码的批大小（文本很小，64 通常足够）"
    )
    parser.add_argument(
        "--split", type=str, default=None,
        metavar="START:END",
        help="可选分片，仅处理 annos[start:end]，用于多进程并行（如 '0:2000'）"
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# ⑧ 主函数
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 加载标注 ----
    print(f"[INFO] 加载标注文件：{args.label_path}")
    annos = load_annotations(args.label_path)
    print(f"[INFO] 共 {len(annos)} 条样本")

    # ---- 可选分片（多进程并行时使用） ----
    if args.split is not None:
        start, end = map(int, args.split.split(":"))
        annos = annos[start:end]
        print(f"[INFO] 分片处理 [{start}, {end})，本分片共 {len(annos)} 条")

    # ---- 统计已完成数量，用于断点续跑提示 ----
    already_done = len(list(Path(args.output_dir).glob("*.pt")))
    print(f"[INFO] 输出目录已有 {already_done} 个 .pt 文件（断点续跑将自动跳过）")

    # 尽早检查 decord，避免加载 CLIP/InternVL 后才发现每条样本都在抽帧处失败、产生 0 个 .pt
    try:
        import decord  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "[FATAL] 未安装 decord，无法从 .mp4 内存抽帧；每条样本都会失败且不会写出 .pt。\n"
            "  pip install decord\n"
            f"（原始错误: {e}）"
        ) from e

    # ---- Few-Shot Prompt ----
    few_shot_prompt = FEW_SHOT_PROMPTS.get(args.dataset, DEFAULT_FEW_SHOT_PROMPT)
    print(f"[INFO] 数据集：{args.dataset}，Prompt 前 80 字符：{few_shot_prompt[:80]}...")

    # ---- 加载 CLIP ----
    print(f"[INFO] 加载 CLIP（{args.clip_arch}）到 {args.clip_device}")
    clip_model, _ = clip.load(args.clip_arch, device=args.clip_device)
    clip_model.eval()
    print("[INFO] CLIP 加载完成")

    # ---- 加载 InternVL2（显式放到单卡，规避 meta tensor 初始化问题）----
    internvl_model, internvl_tokenizer = load_internvl_model(
        args.internvl_path, device=args.clip_device
    )

    # ---- 主循环 ----
    skipped = 0
    for anno in tqdm(annos, desc="提取伪查询特征", dynamic_ncols=True):
        qid, gt_query, vid = normalize_anno(anno)

        if qid is None or not vid or not gt_query:
            skipped += 1
            continue

        try:
            process_one_sample(
                qid=qid,
                gt_query=gt_query,
                vid=vid,
                video_dir=args.video_dir,
                output_dir=args.output_dir,
                internvl_model=internvl_model,
                internvl_tokenizer=internvl_tokenizer,
                clip_model=clip_model,
                clip_device=args.clip_device,
                few_shot_prompt=few_shot_prompt,
                num_frames=args.num_frames,
                top_k=args.top_k,
            )
        except Exception as e:
            print(f"[ERROR] 处理 qid={qid} 时发生未预期异常：{e}")
            skipped += 1

    total_done = len(list(Path(args.output_dir).glob("*.pt")))
    print(f"\n[INFO] 处理完成！本轮跳过/出错 {skipped} 条")
    print(f"[INFO] 输出目录共 {total_done} 个 .pt 文件：{args.output_dir}")


if __name__ == "__main__":
    main()
