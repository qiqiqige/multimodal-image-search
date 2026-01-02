"""通用对比学习训练器（CLIP 兼容）

特点：
- 支持 fp16 混合精度、梯度累积与余弦退火学习率调度
- 可选 LoRA 以降低可训练参数量，适配低显存设备
- 提供只解冻最后 n 层的策略，便于稳定微调
"""

import math
from typing import Any, Dict, List
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator, DistributedDataParallelKwargs
from transformers import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from tqdm import tqdm


class ClipContrastiveTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        processor,
        dataset,
        lr: float = 2e-5,
        weight_decay: float = 0.05,
        warmup_ratio: float = 0.1,
        epochs: int = 3,
        per_device_batch_size: int = 128,
        grad_accum_steps: int = 1,
        num_workers: int = 4,
        fp16: bool = True,
        lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: List[str] = None,
        unfreeze_last_layers: int = 0,
        max_steps_per_epoch: int = 0,
    ):
        """初始化训练组件与数据管线"""
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
        self.acc = Accelerator(mixed_precision="fp16" if fp16 else "no", kwargs_handlers=[ddp_kwargs])
        self.model = model
        self.processor = processor
        self.dataset = dataset
        self.epochs = epochs
        self.grad_accum_steps = grad_accum_steps
        # 自定义 collate：保持文本与图片列表，交由 processor 统一处理
        def _collate(batch):
            texts = [x[0] for x in batch]
            images = [x[1] for x in batch]
            return texts, images
        self.dl = DataLoader(
            dataset,
            batch_size=per_device_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=_collate,
        )
        self.max_steps_per_epoch = max_steps_per_epoch
        if lora:
            # 为常见的投影/前馈模块添加 LoRA 适配
            cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules or ["q_proj", "k_proj", "v_proj", "out_proj", "o_proj", "fc1", "fc2"],
            )
            self.model = get_peft_model(self.model, cfg)
        if unfreeze_last_layers > 0:
            self._unfreeze_last_layers(unfreeze_last_layers)
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
        total_steps = (len(self.dl) // self.grad_accum_steps) * self.epochs
        warmup_steps = int(total_steps * warmup_ratio)
        self.sched = get_cosine_schedule_with_warmup(self.opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        self.model, self.opt, self.dl, self.sched = self.acc.prepare(self.model, self.opt, self.dl, self.sched)

    def _unfreeze_last_layers(self, n: int):
        """仅解冻文本/视觉编码器最后 n 层，以及投影/温度参数"""
        for p in self.model.parameters():
            p.requires_grad = False
        text_blocks = getattr(self.model, "text_model", None)
        vision_blocks = getattr(self.model, "vision_model", None)
        if text_blocks and hasattr(text_blocks, "encoder"):
            enc = text_blocks.encoder
            seq = None
            if hasattr(enc, "layers"):
                seq = enc.layers
            elif hasattr(enc, "layer"):
                seq = enc.layer
            if seq is not None:
                for b in list(seq)[-n:]:
                    for p in b.parameters():
                        p.requires_grad = True
        if vision_blocks and hasattr(vision_blocks, "encoder"):
            venc = vision_blocks.encoder
            vseq = None
            if hasattr(venc, "layers"):
                vseq = venc.layers
            elif hasattr(venc, "layer"):
                vseq = venc.layer
            elif hasattr(venc, "blocks"):
                vseq = venc.blocks
            if vseq is not None:
                for b in list(vseq)[-n:]:
                    for p in b.parameters():
                        p.requires_grad = True
        for name in ["text_projection", "visual_projection", "logit_scale"]:
            m = getattr(self.model, name, None)
            if m is None:
                continue
            for p in (m.parameters() if hasattr(m, "parameters") else [m]):
                p.requires_grad = True

    def fit(self):
        """执行训练循环（支持梯度累积与混合精度）"""
        self.model.train()
        for epoch in range(self.epochs):
            steps_total = self.max_steps_per_epoch if self.max_steps_per_epoch > 0 else len(self.dl)
            pbar = tqdm(total=steps_total, desc=f"Epoch {epoch+1}/{self.epochs}", unit="step")
            for step, batch in enumerate(self.dl):
                texts, images = batch
                inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.acc.device) for k, v in inputs.items()}
                with self.acc.autocast():
                    outputs = self.model(**inputs)
                    logits_i = outputs.logits_per_image
                    logits_t = outputs.logits_per_text
                    labels = torch.arange(logits_i.size(0), device=logits_i.device)
                    loss_i = torch.nn.functional.cross_entropy(logits_i, labels)
                    loss_t = torch.nn.functional.cross_entropy(logits_t, labels)
                    loss = (loss_i + loss_t) * 0.5
                loss = loss / self.grad_accum_steps
                self.acc.backward(loss)
                if (step + 1) % self.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.opt.step()
                    self.sched.step()
                    self.opt.zero_grad()
                pbar.set_postfix({"loss": float(loss.detach().cpu())})
                pbar.update(1)
                if self.max_steps_per_epoch > 0 and (step + 1) >= self.max_steps_per_epoch:
                    break
            pbar.close()
            self.acc.wait_for_everyone()
        self.acc.wait_for_everyone()
