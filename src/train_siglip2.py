"""SigLIP2 微调训练脚本

说明：
- 支持 LoRA 微调（可选），在显存受限设备上降低训练开销
- 默认保持模型大部分参数冻结，仅按需解冻最后若干层
"""

import os
import argparse
from src.data import load_item_images_tsv, load_queries_jsonl, MRTrainPairDataset
from src.models_siglip2 import SigLIP2Wrapper, resolve_siglip2_path
from src.trainer import ClipContrastiveTrainer
from accelerate import Accelerator
import torch


def main():
    """命令行入口：读取数据并执行 SigLIP2 微调"""
    p = argparse.ArgumentParser()
    p.add_argument("--train_imgs_tsv", default="data/train/MR_train_imgs.tsv")
    p.add_argument("--train_queries_jsonl", default="data/train/MR_train_queries.jsonl")
    p.add_argument("--model_dir", default="/root/Public/clip/models/siglip2-so400m-patch16-512")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--per_device_batch_size", type=int, default=128)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--use_lora", action="store_true")
    p.add_argument("--unfreeze_last_layers", type=int, default=0)
    p.add_argument("--limit_train_queries", type=int, default=0)
    p.add_argument("--max_steps_per_epoch", type=int, default=0)
    p.add_argument("--out_dir", default="/root/Public/clip/outputs/models/siglip2_ft_small")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    wrapper = SigLIP2Wrapper(args.model_dir, dtype=torch.float16 if args.fp16 else torch.float32)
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
        lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        unfreeze_last_layers=args.unfreeze_last_layers,
        max_steps_per_epoch=args.max_steps_per_epoch,
    )
    trainer.fit()
    acc = Accelerator()
    to_save = acc.unwrap_model(trainer.model)
    try:
        if args.use_lora and hasattr(to_save, "merge_and_unload"):
            to_save = to_save.merge_and_unload()
    except Exception:
        pass
    to_save.save_pretrained(args.out_dir)
    wrapper.processor.save_pretrained(args.out_dir)


if __name__ == "__main__":
    main()
