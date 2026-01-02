"""单模型评估（验证集）

功能：
- 读取验证数据，构建候选集合（包含所有正例 + 随机负例）
- 分别使用 Chinese-CLIP 与 SigLIP2 编码，进行检索排序
- 计算 recall@1/5/10 及 mean_recall 指标
"""

import argparse
import os
import random
import torch
from typing import Dict, List
from src.data import load_item_images_tsv, load_queries_jsonl, decode_image_b64, collect_candidates_from_queries
from src.models_chclip import ChineseCLIPWrapper, resolve_chclip_path
from src.models_siglip2 import SigLIP2Wrapper, resolve_siglip2_path
from src.metrics import evaluate_mean_recall
from tqdm import tqdm


def compute_text_feat(wrap, text: str, device: torch.device) -> torch.Tensor:
    """根据模型类型编码文本特征并归一化"""
    if isinstance(wrap, SigLIP2Wrapper):
        inputs = wrap.processor(
            text=[text],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feat = wrap.model.get_text_features(**inputs)[0]
            feat = torch.nn.functional.normalize(feat, dim=-1)
        return feat.cpu()
    else:
        inputs = wrap.processor(text=[text], padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            tm = wrap.model.text_model
            t_out = tm(
                input_ids=inputs.get("input_ids"),
                attention_mask=inputs.get("attention_mask"),
                return_dict=True,
            )
            cls = t_out.last_hidden_state[:, 0, :]
            feat = wrap.model.text_projection(cls)[0]
            feat = torch.nn.functional.normalize(feat, dim=-1)
        return feat.cpu()


def compute_img_feats(wrap, img_map: Dict[int, str], device: torch.device) -> Dict[int, torch.Tensor]:
    """批量计算并归一化图片特征"""
    out: Dict[int, torch.Tensor] = {}
    ids = list(img_map.keys())
    for i in tqdm(range(0, len(ids), 64), desc="Encode images", unit="batch"):
        batch_ids = ids[i : i + 64]
        images = [decode_image_b64(img_map[iid]) for iid in batch_ids]
        inputs = wrap.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = wrap.model.get_image_features(**inputs)
            feats = torch.nn.functional.normalize(feats, dim=-1)
        for j, iid in enumerate(batch_ids):
            out[iid] = feats[j].cpu()
    return out


def rank_single(text_feat: torch.Tensor, item_ids: List[int], emb: Dict[int, torch.Tensor], tau: float = 1.0) -> List[int]:
    """单模型基于点积相似度的排序"""
    scores = []
    for iid in item_ids:
        s = tau * float(torch.dot(text_feat, emb[iid]))
        scores.append((iid, s))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [i for i, _ in scores]


def main():
    """命令行入口：评估两种模型在验证集上的表现"""
    p = argparse.ArgumentParser()
    p.add_argument("--val_imgs_tsv", default="/root/Public/clip/data/val/MR_valid_imgs.tsv")
    p.add_argument("--val_queries_jsonl", default="/root/Public/clip/data/val/MR_valid_queries.jsonl")
    p.add_argument("--ch_model_dir", default="/root/Public/clip/outputs/models/chclip_ft_small")
    p.add_argument("--sg_model_dir", default="/root/Public/clip/outputs/models/siglip2_ft_small")
    p.add_argument("--limit_val_queries", type=int, default=0)
    p.add_argument("--out_metrics", default="/root/Public/clip/outputs/results/metrics_val_small.json")
    p.add_argument("--candidate_pool_size", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vimg_map = load_item_images_tsv(args.val_imgs_tsv)
    vqueries = load_queries_jsonl(args.val_queries_jsonl)
    if args.limit_val_queries and args.limit_val_queries > 0:
        vqueries = vqueries[: args.limit_val_queries]
    gt_map = {int(q["query_id"]): [int(i) for i in q.get("item_ids", [])] for q in vqueries}

    ch = ChineseCLIPWrapper(args.ch_model_dir, dtype=torch.float16 if args.fp16 else torch.float32)
    sg = SigLIP2Wrapper(args.sg_model_dir, dtype=torch.float16 if args.fp16 else torch.float32)
    ch.model.to(device)
    sg.model.to(device)

    random.seed(args.seed)
    all_ids = list(vimg_map.keys())
    gt_ids = set(collect_candidates_from_queries(vqueries))
    non_gt = [iid for iid in all_ids if iid not in gt_ids]
    sample_n = max(0, args.candidate_pool_size - len(gt_ids))
    sampled = random.sample(non_gt, min(sample_n, len(non_gt)))
    candidate_ids = list(gt_ids.union(set(sampled)))
    vimg_map_candidates = {iid: vimg_map[iid] for iid in candidate_ids if iid in vimg_map}
    emb_ch = compute_img_feats(ch, vimg_map_candidates, device)
    emb_sg = compute_img_feats(sg, vimg_map_candidates, device)

    preds_ch: Dict[int, List[int]] = {}
    preds_sg: Dict[int, List[int]] = {}
    for q in tqdm(vqueries, desc="Rank queries", unit="q"):
        qid = int(q["query_id"])
        qtext = q["query_text"]
        items = candidate_ids
        t_ch = compute_text_feat(ch, qtext, device)
        t_sg = compute_text_feat(sg, qtext, device)
        preds_ch[qid] = rank_single(t_ch, items, emb_ch, tau=1.0)
        preds_sg[qid] = rank_single(t_sg, items, emb_sg, tau=1.0)
    m_ch = evaluate_mean_recall(preds_ch, gt_map)
    m_sg = evaluate_mean_recall(preds_sg, gt_map)
    print("Chinese-CLIP", m_ch)
    print("SigLIP2", m_sg)
    try:
        import json
        os.makedirs(os.path.dirname(args.out_metrics), exist_ok=True)
        with open(args.out_metrics, "w", encoding="utf-8") as f:
            json.dump({"chinese_clip": m_ch, "siglip2": m_sg}, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


if __name__ == "__main__":
    main()
