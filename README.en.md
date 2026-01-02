Multimodal Image Search Project
=================

This project implements image search functionality based on multimodal models (including ChineseCLIP and SigLIP2), supporting model training, inference, and visualization.

Main Features
-------------
- Supports two multimodal models: ChineseCLIP and SigLIP2
- Provides functions for model training, inference, and evaluation
- Supports ensemble of results from multiple models
- Includes visualization tools
- Supports distributed training

Installation Requirements
-------------------------
Please refer to the requirements.txt file for specific dependency requirements.

Usage
-----

### Model Training
Use the train_chclip.py and train_siglip2.py scripts to train the ChineseCLIP and SigLIP2 models, respectively.

### Inference
Perform inference using infer.py:
```bash
python src/infer.py [arguments]
```

### Evaluation
Evaluate model performance using evaluate.py:
```bash
python src/evaluate.py [arguments]
```

### Visualization
Generate visualization results using visualize.py:
```bash
python src/visualize.py [arguments]
```

Model Architecture
------------------
The project uses two primary models:
1. ChineseCLIPWrapper - for the ChineseCLIP model
2. SigLIP2Wrapper - for the SigLIP2 model

Training Configuration
----------------------
The ClipContrastiveTrainer class supports the following configurations:
- Learning rate (lr)
- Weight decay (weight_decay)
- Warmup ratio (warmup_ratio)
- Number of epochs (epochs)
- Per-device batch size (per_device_batch_size)
- Gradient accumulation steps (grad_accum_steps)
- LoRA fine-tuning parameters

Data Processing
---------------
Supports loading data from the following formats:
- Base64-encoded images
- TSV-formatted image data
- JSONL-formatted query data

Evaluation Metrics
------------------
Model performance is evaluated using the following metrics:
- Recall@K
- Mean Recall

Visualization
-------------
The visualization tool supports:
- Saving relevant images for each query
- Generating image grids
- Outputting visualization results to a specified directory

License
-------
Please refer to the project repository for specific license information.