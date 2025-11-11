# ANLP Assignment 3 - Mixture of Experts for Summarization

This repository contains the implementation of a Sparse Mixture-of-Experts (MoE) model for text summarization on the XSum dataset.

## Project Structure

```
ANLP_ASSGN_3/
├── moe_layer.py           # MoE layer implementations (Top-k, Hash, Token Choice routing)
├── model.py               # Transformer models with MoE
├── train.py               # Training script for MoE models
├── inference.py           # Inference scripts for all models
├── finetune.py           # Fine-tuning scripts for encoder-decoder and instruction models
├── evaluation.py         # Evaluation metrics (ROUGE, BLEU, etc.) from scratch
├── visualization.py      # Visualization utilities for expert usage
├── main.py               # Main execution script
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Features Implemented

### 1. **Sparse MoE Layer** (`moe_layer.py`)
- **SparseMoELayer**: Top-k routing with learnable gate
- **HashRoutingMoE**: Deterministic hash-based routing
- **TokenChoiceRoutingMoE**: Token choice with load balancing
- **LoadBalancer**: Auxiliary loss for balanced expert usage

### 2. **Model Architecture** (`model.py`)
- Transformer Encoder with MoE layers replacing FFN
- Complete Encoder-Decoder architecture
- Support for multiple routing algorithms
- Autoregressive generation capability

### 3. **Training** (`train.py`)
- Full training pipeline with DataLoader
- Load balancing loss integration
- Expert usage tracking
- Checkpoint saving and resume

### 4. **Inference** (`inference.py`)
- BART baseline inference
- Fine-tuned model inference
- Instruction-tuned model inference
- Batch processing support

### 5. **Fine-tuning** (`finetune.py`)
- Encoder-Decoder models (Pegasus, T5)
- Instruction models (Llama, Qwen)
- Learning rate scheduling
- Gradient clipping

### 6. **Evaluation Metrics** (`evaluation.py`)
All metrics implemented from scratch without external libraries:
- **ROUGE-N** (n=1, 2)
- **ROUGE-L** (Longest Common Subsequence)
- **BLEU** score
- **Compression Ratio**
- **Extractiveness**

### 7. **Visualization** (`visualization.py`)
- Expert usage over time
- Training curves
- Routing pattern analysis
- Model comparison plots

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Quick Start - Run All Tasks

```bash
python main.py --task all
```

### Individual Tasks

#### Task 1: BART Baseline Inference
```bash
python main.py --task 1
```

#### Task 2: Fine-tune Encoder-Decoder Model
```bash
python main.py --task 2
# Or with custom model:
python finetune.py --model_type encoder_decoder --model_name google/pegasus-large --num_epochs 3
```

#### Task 3: Instruction-tune Model
```bash
python main.py --task 3
# Or with custom model:
python finetune.py --model_type instruction --model_name meta-llama/Llama-3.2-1B-Instruct --num_epochs 3
```

#### Task 4: Train MoE Transformer
```bash
python main.py --task 4
# Or directly:
python train.py
```

#### Task 5: Run Inference on Fine-tuned Models
```bash
python inference.py
```

#### Task 6: Visualize Expert Usage
```bash
python main.py --task 6
```

## MoE Configuration

The MoE model can be configured with different routing algorithms:

```python
# In train.py, modify the config:
config = {
    'num_experts': 8,        # Number of expert networks
    'top_k': 2,              # Number of experts to activate per token
    'routing_type': 'top_k', # 'top_k', 'hash', or 'token_choice'
    'd_model': 512,
    'nhead': 8,
    'num_encoder_layers': 6,
    ...
}
```

## Routing Algorithms

1. **Top-k Routing**: Learnable gate selects top-k experts based on input
2. **Hash Routing**: Deterministic assignment based on token position
3. **Token Choice Routing**: Tokens choose experts with load balancing

## Evaluation

Run evaluation on generated summaries:

```python
from evaluation import evaluate_predictions, print_evaluation_results

results = evaluate_predictions(predictions, references, documents)
print_evaluation_results(results)
```

Metrics reported:
- ROUGE-1, ROUGE-2, ROUGE-L (Precision, Recall, F1)
- BLEU score
- Compression ratio
- Extractiveness

## Model Selection

### Encoder-Decoder Models (Choose one):
- `google/pegasus-large`
- `google/t5-large`
- `google/t5-base`

### Instruction Models (Choose one):
- `meta-llama/Llama-3.2-1B-Instruct`
- `meta-llama/Llama-3.2-3B-Instruct`
- `Qwen/Qwen2.5-3B-Instruct`

## Dataset

The project uses the **EdinburghNLP/xsum** dataset:
- Training: 204k samples
- Validation: 11.3k samples
- Test: 11.3k samples

## Training Tips

1. **GPU Memory**: MoE models require significant memory. Reduce batch size if OOM.
2. **Load Balancing**: Monitor expert usage to ensure balanced distribution.
3. **Checkpointing**: Models are saved every 5 epochs and when validation improves.
4. **Hyperparameters**: Start with default values and tune based on validation loss.

## Output Files

- `checkpoints/`: Model checkpoints
- `*_results.json`: Inference predictions and references
- `*_evaluation.json`: Evaluation metrics
- `*.png`: Visualization plots
- `history.json`: Training history

## Implementation Notes

All core functionality (MoE layers, routing algorithms, metrics) is implemented from scratch without using external MoE libraries, as required by the assignment.

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers
- Datasets
- NumPy
- Matplotlib
- tqdm

See `requirements.txt` for complete list.

## Analysis and Reporting

Generate comprehensive analysis:

```python
from visualization import create_summary_analysis_report, analyze_routing_patterns

# Summary analysis
create_summary_analysis_report(predictions, references, documents)

# Routing pattern analysis
analyze_routing_patterns(aux_info_list)
```

## Contact

For questions about this implementation, please refer to the code comments or reach out through GitHub Classroom.

## License

This project is for educational purposes as part of the ANLP course assignment.
