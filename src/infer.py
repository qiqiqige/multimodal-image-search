"""单模型测试推理

功能：
- 为指定模型（Chinese-CLIP 或 SigLIP2）在测试集上生成预测
- 将每条 query 的前若干个候选 item 输出到 JSONL
"""

import os
import argparse
import json
import torch
from tqdm import tqdm
from typing import Dict, List
from src.data import load_item_images_tsv, load_queries_jsonl, decode_image_b64
from src.models_chclip import ChineseCLIPWrapper
from src.models_siglip2 import SigLIP2Wrapper

def rank(text_feat: torch.Tensor, item_ids: List[int], emb: Dict[int, torch.Tensor], tau: float) -> List[int]:
    """点积相似度打分并排序"""
    scores = []
    for iid in item_ids:
        s = tau * float(torch.dot(text_feat, emb[iid]))
        scores.append((iid, s))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [i for i, _ in scores]

def compute_item_emb(model, processor, img_map: Dict[int, str], device: torch.device, batch: int) -> Dict[int, torch.Tensor]:
    """批量计算图片嵌入并 L2 归一化"""
    out = {}
    ids = list(img_map.keys())
    for i in tqdm(range(0, len(ids), batch), desc="Encode images", unit="batch"):
        batch_ids = ids[i:i+batch]
        images = [decode_image_b64(img_map[iid]) for iid in batch_ids]
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
            feats = torch.nn.functional.normalize(feats, dim=-1)
        for j, iid in enumerate(batch_ids):
            out[iid] = feats[j].cpu()
    return out

def text_feat(wrap, text: str, device: torch.device) -> torch.Tensor:
    """根据模型类型编码文本特征并归一化"""
    if isinstance(wrap, SigLIP2Wrapper):
        inputs = wrap.processor(text=[text], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = wrap.model.get_text_features(**inputs)[0]
            feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu()
    else:
        inputs = wrap.processor(text=[text], padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            tm = wrap.model.text_model
            tout = tm(
                input_ids=inputs.get("input_ids"),
                attention_mask=inputs.get("attention_mask"),
                return_dict=True,
            )
            cls = tout.last_hidden_state[:, 0, :]
            feats = wrap.model.text_projection(cls)[0]
            feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu()

def main():
    """命令行入口：单模型在测试集上的推理输出"""
    p = argparse.ArgumentParser()
    p.add_argument("--model_type", choices=["chclip", "siglip2"], required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--test_imgs_tsv", default="/root/Public/clip/data/test/MR_test_imgs.tsv")
    p.add_argument("--test_queries_jsonl", default="/root/Public/clip/data/test/MR_test_queries.jsonl")
    p.add_argument("--out_pred_jsonl", default="/root/Public/clip/outputs/results/predictions_test_single.jsonl")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--batch_img", type=int, default=64)
    p.add_argument("--fp16", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model_type == "chclip":
        wrap = ChineseCLIPWrapper(args.model_dir, dtype=torch.float16 if args.fp16 else torch.float32)
    else:
        wrap = SigLIP2Wrapper(args.model_dir, dtype=torch.float16 if args.fp16 else torch.float32)
    wrap.model.to(device)
    img_map = load_item_images_tsv(args.test_imgs_tsv)
    queries = load_queries_jsonl(args.test_queries_jsonl)
    emb = compute_item_emb(wrap.model, wrap.processor, img_map, device, args.batch_img)
    with open(args.out_pred_jsonl, "w", encoding="utf-8") as out:
        for q in tqdm(queries, desc="Predict test", unit="q"):
            qid = int(q["query_id"])
            qtext = q["query_text"]
            tf = text_feat(wrap, qtext, device)
            ranked = rank(tf, list(img_map.keys()), emb, args.tau)
            out.write(json.dumps({"query_id": qid, "query_text": qtext, "item_ids": ranked[:10]}, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
