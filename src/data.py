"""数据加载与解码工具

本模块负责：
- 读取电商检索赛题的 TSV 图片数据与 JSONL 查询数据
- 将 base64 编码的图片内容解码为 PIL.Image.Image
- 组装训练与评估所需的数据集结构

约定：
- 图片 TSV 文件格式为：item_id\\timage_base64
- 查询 JSONL 格式参考赛题说明，训练/验证包含 item_ids，测试不包含
"""

import base64
import json
from io import BytesIO
from typing import Dict, List, Tuple, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset


def decode_image_b64(s: str) -> Image.Image:
    """将 base64（urlsafe）编码的字符串解码为 PIL Image

    说明：
    - 数据集中图片内容采用 base64 编码，部分平台写入时使用 urlsafe 变体
    - 统一使用 base64.urlsafe_b64decode 进行解码更稳妥
    """
    return Image.open(BytesIO(base64.urlsafe_b64decode(s)))


def load_item_images_tsv(path: str) -> Dict[int, str]:
    """读取 TSV 图片表，返回 {item_id: image_base64} 映射"""
    m: Dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            m[int(parts[0])] = parts[1]
    return m


def load_queries_jsonl(path: str) -> List[Dict]:
    """读取 JSONL 查询文件，返回每行 JSON 组成的列表"""
    items: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


class MRTrainPairDataset(Dataset):
    """将 (query_text, item_image) 配对，用于对比学习训练

    策略：
    - 对于每条 query，取其第一个正样本 item_id 的图片作为正例
    - 可通过 sample_multiple > 1 扩增配对条数（简单重复）
    """
    def __init__(self, img_map: Dict[int, str], queries: List[Dict], sample_multiple: int = 1):
        self.img_map = img_map
        self.pairs: List[Tuple[str, str]] = []
        for q in queries:
            qtext = q["query_text"]
            ids = q.get("item_ids", [])
            if not ids:
                continue
            for _ in range(sample_multiple):
                img_b64 = self.img_map.get(int(ids[0]))
                if img_b64:
                    self.pairs.append((qtext, img_b64))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[str, Image.Image]:
        """返回 (query_text, decoded_image)"""
        qtext, img_b64 = self.pairs[idx]
        return qtext, decode_image_b64(img_b64)


class MRQueryEvalDataset(Dataset):
    """评估阶段使用的查询数据集（按行返回字典）"""
    def __init__(self, queries: List[Dict]):
        self.queries = queries

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int) -> Dict:
        return self.queries[idx]


def collect_candidates_from_queries(queries: List[Dict]) -> List[int]:
    """从查询的 item_ids 中收集可能的候选集合（去重、排序）"""
    s = set()
    for q in queries:
        for iid in q.get("item_ids", []):
            s.add(int(iid))
    return list(sorted(s))
