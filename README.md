多模态图像搜索项目
=================

这个项目实现了基于多模态模型（包括ChineseCLIP和SigLIP2）的图像搜索功能，支持模型训练、推理和可视化。

主要功能特性
-------------
- 支持两种多模态模型：ChineseCLIP和SigLIP2
- 提供模型训练、推理和评估功能
- 支持多模型结果集成
- 包含可视化工具
- 支持分布式训练

安装要求
------------
请查看requirements.txt文件了解具体的依赖要求。

使用方法
---------

### 模型训练
使用train_chclip.py和train_siglip2.py脚本分别训练ChineseCLIP和SigLIP2模型。

### 推理
使用infer.py进行推理：
```bash
python src/infer.py [参数]
```

### 评估
使用evaluate.py评估模型性能：
```bash
python src/evaluate.py [参数]
```

### 可视化
使用visualize.py创建可视化结果：
```bash
python src/visualize.py [参数]
```

模型结构
---------
项目使用两种主要模型：
1. ChineseCLIPWrapper - 用于ChineseCLIP模型
2. SigLIP2Wrapper - 用于SigLIP2模型

训练配置
---------
通过ClipContrastiveTrainer类支持以下配置：
- 学习率(lr)
- 权重衰减(weight_decay)
- 预热比例(warmup_ratio)
- 训练轮数(epochs)
- 批处理大小(per_device_batch_size)
- 梯度累积步数(grad_accum_steps)
- LoRA微调参数

数据处理
---------
支持从以下格式加载数据：
- Base64编码的图像
- TSV格式的图像数据
- JSONL格式的查询数据

评估指标
----------
使用以下指标评估模型性能：
- Recall@K
- 平均召回率(mean_recall)

可视化
-------
可视化工具支持：
- 为每个查询保存相关图像
- 创建图像网格
- 输出可视化结果到指定目录

许可证
-------
请查看项目仓库获取具体的许可证信息。