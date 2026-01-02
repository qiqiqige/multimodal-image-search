"""模型集成与参数搜索

功能：
- 分别计算 Chinese-CLIP 与 SigLIP2 的图片与文本特征
- 在验证集上进行权重 w 与温度缩放 tau 的网格搜索
- 以最优参数在测试集上推断并输出预测结果

记号：
- w ∈ [0,1] 为两模型分数的线性加权系数
- tau_ch、tau_sg 为各模型的温度缩放因子（影响相似度尺度）
"""

import os
import argparse
import numpy as np
import json
from typing import Dict, List, Tuple
from tqdm import tqdm
import torch
from src.data import load_item_images_tsv, load_queries_jsonl, decode_image_b64
from src.models_chclip import ChineseCLIPWrapper, resolve_chclip_path
from src.models_siglip2 import SigLIP2Wrapper, resolve_siglip2_path
from src.metrics import evaluate_mean_recall


def compute_item_embeddings_chclip(wrap: ChineseCLIPWrapper, img_map: Dict[int, str], device: torch.device, batch: int) -> Dict[int, torch.Tensor]:
    """批量计算 Chinese-CLIP 的图片特征并归一化"""
    out: Dict[int, torch.Tensor] = {}
    ids = list(img_map.keys())
    for i in tqdm(range(0, len(ids), batch), desc="CH image embeddings", unit="batch"):
        batch_ids = ids[i : i + batch]
        images = [decode_image_b64(img_map[iid]) for iid in batch_ids]
        inputs = wrap.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = wrap.model.get_image_features(**inputs)
            feats = torch.nn.functional.normalize(feats, dim=-1)
        for j, iid in enumerate(batch_ids):
            out[iid] = feats[j].cpu()
    return out


def compute_item_embeddings_siglip2(wrap: SigLIP2Wrapper, img_map: Dict[int, str], device: torch.device, batch: int) -> Dict[int, torch.Tensor]:
    """批量计算 SigLIP2 的图片特征并归一化"""
    out: Dict[int, torch.Tensor] = {}
    ids = list(img_map.keys())
    for i in tqdm(range(0, len(ids), batch), desc="SG image embeddings", unit="batch"):
        batch_ids = ids[i : i + batch]
        images = [decode_image_b64(img_map[iid]) for iid in batch_ids]
        inputs = wrap.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = wrap.model.get_image_features(**inputs)
            feats = torch.nn.functional.normalize(feats, dim=-1)
        for j, iid in enumerate(batch_ids):
            out[iid] = feats[j].cpu()
    return out


def _emb_dict_to_matrix(emb: Dict[int, torch.Tensor], device: torch.device) -> Tuple[List[int], torch.Tensor]:
    """将 {id: 特征} 映射转为按 id 排列的矩阵，便于矩阵乘法检索"""
    ids = list(emb.keys())
    mat = torch.stack([emb[i] for i in ids], dim=0).to(device)
    return ids, mat


def _compute_text_feats_maps(
    wrap_ch: ChineseCLIPWrapper,
    wrap_sg: SigLIP2Wrapper,
    queries: List[Dict],
    device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """为每条 query 计算两模型的文本特征并归一化"""
    t_ch: Dict[int, torch.Tensor] = {}
    t_sg: Dict[int, torch.Tensor] = {}
    for q in tqdm(queries, desc="Encode text", unit="q"):
        qid = int(q["query_id"])
        qtext = q["query_text"]
        inp_ch = wrap_ch.processor(text=[qtext], padding=True, return_tensors="pt")
        inp_ch = {k: v.to(device) for k, v in inp_ch.items()}
        inp_sg = wrap_sg.processor(
            text=[qtext],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        inp_sg = {k: v.to(device) for k, v in inp_sg.items()}
        with torch.no_grad():
            if hasattr(wrap_ch.model, "text_model") and hasattr(wrap_ch.model, "text_projection"):
                tm = wrap_ch.model.text_model
                tout = tm(
                    input_ids=inp_ch.get("input_ids"),
                    attention_mask=inp_ch.get("attention_mask"),
                    return_dict=True,
                )
                cls = tout.last_hidden_state[:, 0, :]
                fch = wrap_ch.model.text_projection(cls)[0]
            else:
                fch = wrap_ch.model.get_text_features(**inp_ch)[0]
            fch = torch.nn.functional.normalize(fch, dim=-1).to(device)
            fsg = wrap_sg.model.get_text_features(**inp_sg)[0]
            fsg = torch.nn.functional.normalize(fsg, dim=-1).to(device)
        t_ch[qid] = fch
        t_sg[qid] = fsg
    return t_ch, t_sg


def rank_for_query(
    text_feat_ch: torch.Tensor,
    text_feat_sg: torch.Tensor,
    item_ids: List[int],
    emb_ch: Dict[int, torch.Tensor],
    emb_sg: Dict[int, torch.Tensor],
    w: float,
    tau_ch: float,
    tau_sg: float,
) -> List[int]:
    """对单条查询进行加权融合打分与排序"""
    scores = []
    for iid in item_ids:
        ic = emb_ch[iid]
        isg = emb_sg[iid]
        sc = tau_ch * float(torch.dot(text_feat_ch, ic))
        ss = tau_sg * float(torch.dot(text_feat_sg, isg))
        s = w * sc + (1.0 - w) * ss
        scores.append((iid, s))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [i for i, _ in scores]


def grid_search_weight(
    wrap_ch: ChineseCLIPWrapper,
    wrap_sg: SigLIP2Wrapper,
    val_queries: List[Dict],
    emb_ch: Dict[int, torch.Tensor],
    emb_sg: Dict[int, torch.Tensor],
    device: torch.device,
    w_step: float = 0.2,
    tau_values: List[float] = None,
) -> Tuple[float, float, float]:
    """在验证集上网格搜索融合权重与温度系数，返回最佳 (w, tau_ch, tau_sg)"""
    best = (0.5, 1.0, 1.0)
    best_score = -1.0
    gt_map = {int(q["query_id"]): [int(i) for i in q.get("item_ids", [])] for q in val_queries}
    ids_ch, E_ch = _emb_dict_to_matrix(emb_ch, device)
    ids_sg, E_sg = _emb_dict_to_matrix(emb_sg, device)
    t_ch_map, t_sg_map = _compute_text_feats_maps(wrap_ch, wrap_sg, val_queries, device)
    if tau_values is None:
        tau_values = [0.75, 1.0, 1.5]
    ws = np.arange(0.0, 1.0 + 1e-6, w_step)
    for w in ws:
        for tau_ch in tau_values:
            for tau_sg in tau_values:
                preds: Dict[int, List[int]] = {}
                for q in tqdm(val_queries, desc=f"Grid w={w:.2f}, tau_ch={tau_ch}, tau_sg={tau_sg}", leave=False):
                    qid = int(q["query_id"])
                    t_ch = t_ch_map[qid]
                    t_sg = t_sg_map[qid]
                    with torch.no_grad():
                        sc = float(tau_ch) * (E_ch @ t_ch)
                        ss = float(tau_sg) * (E_sg @ t_sg)
                        s = float(w) * sc + (1.0 - float(w)) * ss
                    order = torch.argsort(s, descending=True).tolist()
                    ranked = [ids_ch[i] for i in order]
                    preds[qid] = ranked
                m = evaluate_mean_recall(preds, gt_map)
                if m["mean_recall"] > best_score:
                    best = (float(w), float(tau_ch), float(tau_sg))
                    best_score = m["mean_recall"]
    return best


def main():
    """命令行入口：执行验证网格搜索与测试预测"""
    p = argparse.ArgumentParser()
    p.add_argument("--val_imgs_tsv", default="/root/Public/clip/data/val/MR_valid_imgs.tsv")
    p.add_argument("--val_queries_jsonl", default="/root/Public/clip/data/val/MR_valid_queries.jsonl")
    p.add_argument("--test_imgs_tsv", default="/root/Public/clip/data/test/MR_test_imgs.tsv")
    p.add_argument("--test_queries_jsonl", default="/root/Public/clip/data/test/MR_test_queries.jsonl")
    p.add_argument("--ch_model_dir", default="/root/Public/clip/outputs/models/chclip_ft_small")
    p.add_argument("--sg_model_dir", default="/root/Public/clip/outputs/models/siglip2_ft_small")
    p.add_argument("--limit_val_queries", type=int, default=0)
    p.add_argument("--candidate_pool_size", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit_test_queries", type=int, default=0)
    p.add_argument("--out_pred_jsonl", default="/root/Public/clip/outputs/results/predictions_test_small.jsonl")
    p.add_argument("--out_metrics", default="/root/Public/clip/outputs/results/metrics_val_ensemble_small.json")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--batch_img_ch", type=int, default=64)
    p.add_argument("--batch_img_sg", type=int, default=64)
    p.add_argument("--grid_w_step", type=float, default=0.2)
    p.add_argument("--grid_tau_values", type=str, default="0.75,1.0,1.5")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ch = ChineseCLIPWrapper(args.ch_model_dir, dtype=torch.float16 if args.fp16 else torch.float32)
    sg = SigLIP2Wrapper(args.sg_model_dir, dtype=torch.float16 if args.fp16 else torch.float32)
    ch.model.to(device)
    sg.model.to(device)
    vimg_map = load_item_images_tsv(args.val_imgs_tsv)
    timg_map = load_item_images_tsv(args.test_imgs_tsv)
    vqueries = load_queries_jsonl(args.val_queries_jsonl)
    if args.limit_val_queries and args.limit_val_queries > 0:
        vqueries = vqueries[: args.limit_val_queries]
    # Build candidate pool for validation to avoid ranking across entire set
    import random
    random.seed(args.seed)
    all_ids = list(vimg_map.keys())
    gt_ids = set()
    for q in vqueries:
        for iid in q.get("item_ids", []):
            gt_ids.add(int(iid))
    non_gt = [iid for iid in all_ids if iid not in gt_ids]
    sample_n = max(0, args.candidate_pool_size - len(gt_ids))
    sampled = random.sample(non_gt, min(sample_n, len(non_gt)))
    candidate_ids = list(gt_ids.union(set(sampled)))
    vimg_map_pool = {iid: vimg_map[iid] for iid in candidate_ids}
    emb_ch_val = compute_item_embeddings_chclip(ch, vimg_map_pool, device, args.batch_img_ch)
    emb_sg_val = compute_item_embeddings_siglip2(sg, vimg_map_pool, device, args.batch_img_sg)
    tau_vals = [float(x) for x in args.grid_tau_values.split(",")]
    w, tau_ch, tau_sg = grid_search_weight(ch, sg, vqueries, emb_ch_val, emb_sg_val, device, args.grid_w_step, tau_vals)
    # Save ensemble metrics with best params on validation
    gt_map = {int(q["query_id"]): [int(i) for i in q.get("item_ids", [])] for q in vqueries}
    preds: Dict[int, List[int]] = {}
    ids_ch_val, E_ch_val = _emb_dict_to_matrix(emb_ch_val, device)
    ids_sg_val, E_sg_val = _emb_dict_to_matrix(emb_sg_val, device)
    t_ch_map_val, t_sg_map_val = _compute_text_feats_maps(ch, sg, vqueries, device)
    for q in tqdm(vqueries, desc="Validate ensemble", unit="q"):
        qid = int(q["query_id"])
        t_ch = t_ch_map_val[qid]
        t_sg = t_sg_map_val[qid]
        with torch.no_grad():
            sc = float(tau_ch) * (E_ch_val @ t_ch)
            ss = float(tau_sg) * (E_sg_val @ t_sg)
            s = float(w) * sc + (1.0 - float(w)) * ss
        order = torch.argsort(s, descending=True).tolist()
        ranked = [ids_ch_val[i] for i in order]
        preds[qid] = ranked
    m = evaluate_mean_recall(preds, gt_map)
    try:
        os.makedirs(os.path.dirname(args.out_metrics), exist_ok=True)
        with open(args.out_metrics, "w", encoding="utf-8") as f:
            json.dump({"best": {"w": w, "tau_ch": tau_ch, "tau_sg": tau_sg}, "metrics": m}, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    emb_ch_test = compute_item_embeddings_chclip(ch, timg_map, device, args.batch_img_ch)
    emb_sg_test = compute_item_embeddings_siglip2(sg, timg_map, device, args.batch_img_sg)
    tqueries = load_queries_jsonl(args.test_queries_jsonl)
    if args.limit_test_queries and args.limit_test_queries > 0:
        tqueries = tqueries[: args.limit_test_queries]
    with open(args.out_pred_jsonl, "w", encoding="utf-8") as out:
        ids_ch_test, E_ch_test = _emb_dict_to_matrix(emb_ch_test, device)
        ids_sg_test, E_sg_test = _emb_dict_to_matrix(emb_sg_test, device)
        t_ch_map_test, t_sg_map_test = _compute_text_feats_maps(ch, sg, tqueries, device)
        for q in tqdm(tqueries, desc="Predict test", unit="q"):
            qid = int(q["query_id"])
            qtext = q["query_text"]
            t_ch = t_ch_map_test[qid]
            t_sg = t_sg_map_test[qid]
            with torch.no_grad():
                sc = float(tau_ch) * (E_ch_test @ t_ch)
                ss = float(tau_sg) * (E_sg_test @ t_sg)
                s = float(w) * sc + (1.0 - float(w)) * ss
            order = torch.argsort(s, descending=True).tolist()
            ranked = [ids_ch_test[i] for i in order]
            out.write(json.dumps({"query_id": qid, "query_text": qtext, "item_ids": ranked[:10]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
