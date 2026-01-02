"""Chinese-CLIP 微调训练脚本

说明：
- 采用对比学习损失（图像-文本互相监督）进行微调
- 支持仅解冻最后若干层以控制训练稳定性与显存占用
"""

import os
import argparse
from src.data import load_item_images_tsv, load_queries_jsonl, MRTrainPairDataset
from src.models_chclip import ChineseCLIPWrapper, resolve_chclip_path
from src.trainer import ClipContrastiveTrainer
from accelerate import Accelerator
import torch


def main():
    """命令行入口：读取数据并执行微调训练"""
    p = argparse.ArgumentParser()
    p.add_argument("--train_imgs_tsv", default="data/train/MR_train_imgs.tsv")
    p.add_argument("--train_queries_jsonl", default="data/train/MR_train_queries.jsonl")
    p.add_argument("--model_dir", default="/root/Public/clip/models/chinese-clip-vit-huge-patch14")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--per_device_batch_size", type=int, default=64)
    p.add_argument("--grad_accum_steps", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--unfreeze_last_layers", type=int, default=8)
    p.add_argument("--limit_train_queries", type=int, default=0)
    p.add_argument("--max_steps_per_epoch", type=int, default=0)
    p.add_argument("--out_dir", default="/root/Public/clip/outputs/models/chclip_ft")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    wrapper = ChineseCLIPWrapper(args.model_dir, dtype=torch.float16 if args.fp16 else torch.float32)
    img_map = load_item_images_tsv(args.train_imgs_tsv)
    queries = load_queries_jsonl(args.train_queries_jsonl)
    if args.limit_train_queries and args.limit_train_queries > 0:
        queries = queries[: args.limit_train_queries]
    ds = MRTrainPairDataset(img_map, queries, sample_multiple=1)
    trainer = ClipContrastiveTrainer(
        model=wrapper.model,
        processor=wrapper.processor,
        dataset=ds,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        epochs=args.epochs,
        per_device_batch_size=args.per_device_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        fp16=args.fp16,
        lora=False,
        unfreeze_last_layers=args.unfreeze_last_layers,
        max_steps_per_epoch=args.max_steps_per_epoch,
    )
    trainer.fit()
    acc = Accelerator()
    to_save = acc.unwrap_model(trainer.model)
    to_save.save_pretrained(args.out_dir)
    wrapper.processor.save_pretrained(args.out_dir)


if __name__ == "__main__":
    main()
