"""SigLIP2 包装器

目的：
- 统一封装 Processor 与 Model 的加载与特征提取接口
- 支持从 LoRA 适配器目录恢复（存在 adapter_config.json 时）
"""

import os
import json
from typing import Any, Tuple
import torch
from transformers import AutoModel, AutoProcessor
from peft import PeftModel


def resolve_siglip2_path(preferred: str, fallback: str) -> str:
    """在多个备选目录间解析可用的模型路径"""
    if os.path.isdir(preferred):
        return preferred
    if os.path.isdir(fallback):
        return fallback
    return preferred


class SigLIP2Wrapper(torch.nn.Module):
    def __init__(self, model_dir: str, dtype: torch.dtype = torch.float16):
        """加载 Processor 与 Model，优先尝试从 LoRA 目录合并基座模型

        说明：
        - 当 adapter_config.json 存在时，从配置解析 base_model 路径进行恢复
        - 若 Processor 无法从适配器目录加载，则回退到基座模型目录
        """
        super().__init__()
        adapter_cfg = os.path.join(model_dir, "adapter_config.json")
        if os.path.exists(adapter_cfg):
            with open(adapter_cfg, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            base = cfg.get("base_model_name_or_path") or cfg.get("base_model_name")
            if base is None:
                base = model_dir
            self.processor = None
            try:
                self.processor = AutoProcessor.from_pretrained(model_dir)
            except Exception:
                pass
            if self.processor is None:
                self.processor = AutoProcessor.from_pretrained(base)
            base_model = AutoModel.from_pretrained(base, torch_dtype=dtype)
            self.model = PeftModel.from_pretrained(base_model, model_dir)
        else:
            self.processor = AutoProcessor.from_pretrained(model_dir)
            self.model = AutoModel.from_pretrained(model_dir, torch_dtype=dtype)

    def get_text_features(self, texts: Any) -> torch.Tensor:
        """便捷文本特征接口（SigLIP2 推荐使用固定长度截断与 padding）"""
        inputs = self.processor(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with torch.no_grad():
            feats = self.model.get_text_features(**inputs)
        return feats

    def get_image_features(self, images: Any) -> torch.Tensor:
        """便捷图片特征接口（与 HuggingFace 行为保持一致）"""
        inputs = self.processor(images=images, return_tensors="pt")
        with torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        return feats

    def forward(self, images: Any, texts: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """同时输入文本与图片，返回对比学习所需的 logit"""
        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True,
        )
        outputs = self.model(**inputs)
        return outputs.logits_per_image, outputs.logits_per_text
