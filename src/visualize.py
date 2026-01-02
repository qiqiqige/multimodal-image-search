"""预测结果可视化

功能：
- 读取测试集预测 JSONL，将每条 query 的 Top-K 图片保存到文件夹
- 生成网格图便于快速浏览与人工评估
"""

import os
import argparse
import json
from typing import Dict, List
from PIL import Image, ImageDraw, ImageFont
from src.data import load_item_images_tsv, load_queries_jsonl, decode_image_b64
from tqdm import tqdm


def save_images_for_query(query_id: int, item_ids: List[int], img_map: Dict[int, str], out_dir: str, topk: int = 10):
    """为某个查询保存 Top-K 图片至独立目录，返回目录与图片路径列表"""
    q_out = os.path.join(out_dir, str(query_id))
    os.makedirs(q_out, exist_ok=True)
    paths = []
    for rank, iid in enumerate(item_ids[:topk], start=1):
        b64 = img_map.get(int(iid))
        if not b64:
            continue
        img = decode_image_b64(b64).convert("RGB")
        p = os.path.join(q_out, f"{rank:02d}_{iid}.jpg")
        img.save(p, format="JPEG", quality=90)
        paths.append(p)
    return q_out, paths


def make_grid(paths: List[str], out_path: str, cols: int = 5, thumb_size: int = 224):
    """根据已保存图片生成网格拼图并写入磁盘"""
    if not paths:
        return
    imgs = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail((thumb_size, thumb_size))
            imgs.append(im)
        except Exception:
            pass
    if not imgs:
        return
    rows = (len(imgs) + cols - 1) // cols
    W = cols * thumb_size
    H = rows * thumb_size
    grid = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    for idx, im in enumerate(imgs):
        r = idx // cols
        c = idx % cols
        x = c * thumb_size
        y = r * thumb_size
        grid.paste(im, (x, y))
        draw.text((x + 5, y + 5), str(idx + 1), fill=(0, 0, 0))
    grid.save(out_path, format="JPEG", quality=90)


def main():
    """命令行入口：将预测结果转为图片网格与文本说明"""
    p = argparse.ArgumentParser()
    p.add_argument("--pred_jsonl", default="/root/Public/clip/outputs/results/predictions_test_ensemble.jsonl")
    p.add_argument("--test_imgs_tsv", default="/root/Public/clip/data/test/MR_test_imgs.tsv")
    p.add_argument("--test_queries_jsonl", default="/root/Public/clip/data/test/MR_test_queries.jsonl")
    p.add_argument("--out_dir", default="/root/Public/clip/outputs/vis_ensemble")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--limit_queries", type=int, default=10)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    img_map = load_item_images_tsv(args.test_imgs_tsv)
    queries = load_queries_jsonl(args.test_queries_jsonl)
    qtext_map = {int(q["query_id"]): q["query_text"] for q in queries}
    with open(args.pred_jsonl, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if args.limit_queries and args.limit_queries > 0:
        lines = lines[: args.limit_queries]
    for line in tqdm(lines, desc="Visualize predictions", unit="q"):
        rec = json.loads(line)
        qid = int(rec["query_id"])
        items = [int(i) for i in rec["item_ids"]]
        q_out, paths = save_images_for_query(qid, items, img_map, args.out_dir, topk=args.topk)
        grid_path = os.path.join(q_out, "grid.jpg")
        make_grid(paths, grid_path, cols=5, thumb_size=224)
        qt = qtext_map.get(qid, "")
        with open(os.path.join(q_out, "query.txt"), "w", encoding="utf-8") as tf:
            tf.write(qt)


if __name__ == "__main__":
    main()
