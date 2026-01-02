"""检索评估指标

提供：
- recall@k：前 k 个检索结果中命中任一正例则记为 1，否则 0
- evaluate_mean_recall：计算 R@1/5/10 以及三者的均值
"""

from typing import List, Dict
import numpy as np


def recall_at_k(pred: List[int], gt: List[int], k: int) -> float:
    """计算单条查询在前 k 个结果的召回命中"""
    topk = set(pred[:k])
    return 1.0 if any(i in topk for i in gt) else 0.0


def evaluate_mean_recall(preds: Dict[int, List[int]], gt_map: Dict[int, List[int]]) -> Dict[str, float]:
    """计算整体的 R@1/5/10 与 mean_recall"""
    r1 = []
    r5 = []
    r10 = []
    for qid, gt in gt_map.items():
        p = preds.get(qid, [])
        r1.append(recall_at_k(p, gt, 1))
        r5.append(recall_at_k(p, gt, 5))
        r10.append(recall_at_k(p, gt, 10))
    R1 = float(np.mean(r1)) if r1 else 0.0
    R5 = float(np.mean(r5)) if r5 else 0.0
    R10 = float(np.mean(r10)) if r10 else 0.0
    MR = (R1 + R5 + R10) / 3.0
    return {"recall@1": R1, "recall@5": R5, "recall@10": R10, "mean_recall": MR}
