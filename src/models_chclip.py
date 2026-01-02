"""Chinese-CLIP 包装器

目的：
- 统一封装 Processor 与 Model 的加载与特征提取接口
- 兼容推理与训练阶段的常见调用方式
"""

import os
from typing import Any, Dict, Tuple
import torch
from transformers import AutoModel, AutoProcessor


def resolve_chclip_path(preferred: str, fallback: str) -> str:
    """在多个备选目录间解析可用的模型路径"""
    if os.path.isdir(preferred):
        return preferred
    if os.path.isdir(fallback):
        return fallback
    return preferred


class ChineseCLIPWrapper(torch.nn.Module):
    def __init__(self, model_dir: str, dtype: torch.dtype = torch.float16):
        """加载 Processor 与 Model

        参数：
        - model_dir：本地模型目录（含配置与权重）
        - dtype：模型计算精度（训练/推理时可选 fp16/fp32）
        """
        super().__init__()
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir, dtype=dtype)

    def get_text_features(self, texts: Any) -> torch.Tensor:
        """便捷文本特征接口（与 HuggingFace 行为保持一致）"""
        inputs = self.processor(text=texts, padding=True, return_tensors="pt")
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
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        outputs = self.model(**inputs)
        return outputs.logits_per_image, outputs.logits_per_text
