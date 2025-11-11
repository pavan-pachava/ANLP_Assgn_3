"""
Visualization and analysis utilities
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict
from collections import Counter


def visualize_expert_usage(history_file: str, save_path: str = 'expert_usage.png'):
    """
    Visualize expert usage over time from training history
    
    Args:
        history_file: Path to training history JSON file
        save_path: Path to save the visualization
    """
    # Load history
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    expert_usage = history.get('expert_usage', [])
    
    if not expert_usage:
        print("No expert usage data found in history")
        return
    
    # Convert to numpy array
    expert_usage = np.array(expert_usage)
    num_experts = expert_usage.shape[1]
    num_epochs = expert_usage.shape[0]
    
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Expert usage over time
    ax = axes[0]
    for i in range(num_experts):
        ax.plot(range(num_epochs), expert_usage[:, i], label=f'Expert {i}', marker='o')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Token Count')
    ax.set_title('Expert Usage Over Training')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Expert usage distribution (final epoch)
    ax = axes[1]
    final_usage = expert_usage[-1]
    bars = ax.bar(range(num_experts), final_usage, color='skyblue', edgecolor='navy')
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom')
    
    ax.set_xlabel('Expert ID')
    ax.set_ylabel('Token Count')
    ax.set_title('Expert Usage Distribution (Final Epoch)')
    ax.set_xticks(range(num_experts))
    ax.grid(True, alpha=0.3, axis='y')
    
    # Calculate balance metric
    total = final_usage.sum()
    if total > 0:
        expert_fractions = final_usage / total
        uniform = np.ones(num_experts) / num_experts
        imbalance = np.abs(expert_fractions - uniform).sum()
        ax.text(0.98, 0.98, f'Load Imbalance: {imbalance:.4f}',
                transform=ax.transAxes,
                ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Expert usage visualization saved to {save_path}')
    plt.close()


def visualize_training_curves(history_file: str, save_path: str = 'training_curves.png'):
    """
    Visualize training and validation loss curves
    
    Args:
        history_file: Path to training history JSON file
        save_path: Path to save the visualization
    """
    # Load history
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    train_loss = history.get('train_loss', [])
    val_loss = history.get('val_loss', [])
    
    if not train_loss:
        print("No training history found")
        return
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(train_loss) + 1)
    
    ax.plot(epochs, train_loss, label='Training Loss', marker='o', linewidth=2)
    if val_loss:
        ax.plot(epochs, val_loss, label='Validation Loss', marker='s', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add min/max annotations
    if val_loss:
        min_val_loss = min(val_loss)
        min_epoch = val_loss.index(min_val_loss) + 1
        ax.annotate(f'Best: {min_val_loss:.4f}',
                    xy=(min_epoch, min_val_loss),
                    xytext=(10, 10),
                    textcoords='offset points',
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Training curves saved to {save_path}')
    plt.close()


def analyze_routing_patterns(aux_info_list: List[Dict], save_path: str = 'routing_analysis.txt'):
    """
    Analyze routing patterns from MoE auxiliary information
    
    Args:
        aux_info_list: List of auxiliary info dictionaries from MoE layers
        save_path: Path to save the analysis
    """
    analysis = []
    analysis.append("="*60)
    analysis.append("MoE Routing Pattern Analysis")
    analysis.append("="*60)
    
    for layer_idx, aux_info in enumerate(aux_info_list):
        analysis.append(f"\nLayer {layer_idx + 1}:")
        analysis.append("-" * 40)
        
        if 'expert_counts' in aux_info:
            expert_counts = aux_info['expert_counts'].cpu().numpy()
            total = expert_counts.sum()
            
            analysis.append(f"Total tokens: {int(total)}")
            analysis.append(f"\nExpert utilization:")
            
            for i, count in enumerate(expert_counts):
                percentage = (count / total * 100) if total > 0 else 0
                analysis.append(f"  Expert {i}: {int(count):6d} tokens ({percentage:5.2f}%)")
            
            # Calculate balance metrics
            if total > 0:
                expert_fractions = expert_counts / total
                num_experts = len(expert_counts)
                uniform = np.ones(num_experts) / num_experts
                
                # Load imbalance (L1 distance from uniform)
                imbalance = np.abs(expert_fractions - uniform).sum()
                
                # Coefficient of variation
                cv = np.std(expert_counts) / np.mean(expert_counts) if np.mean(expert_counts) > 0 else 0
                
                analysis.append(f"\nBalance Metrics:")
                analysis.append(f"  Load Imbalance (L1): {imbalance:.4f}")
                analysis.append(f"  Coefficient of Variation: {cv:.4f}")
                analysis.append(f"  Min Usage: {expert_counts.min():.0f} ({expert_counts.min()/total*100:.2f}%)")
                analysis.append(f"  Max Usage: {expert_counts.max():.0f} ({expert_counts.max()/total*100:.2f}%)")
        
        if 'top_k_indices' in aux_info:
            top_k_indices = aux_info['top_k_indices'].cpu().numpy()
            analysis.append(f"\nTop-k routing statistics:")
            analysis.append(f"  Shape: {top_k_indices.shape}")
    
    # Save analysis
    with open(save_path, 'w') as f:
        f.write('\n'.join(analysis))
    
    print(f'Routing analysis saved to {save_path}')
    print('\n'.join(analysis))


def compare_model_results(results_files: List[str], metric: str = 'rouge-1'):
    """
    Compare results from multiple models
    
    Args:
        results_files: List of paths to result JSON files
        metric: Metric to compare (e.g., 'rouge-1', 'rouge-2', 'bleu')
    """
    models = []
    scores = []
    
    for file in results_files:
        with open(file, 'r') as f:
            results = json.load(f)
            model_name = results.get('model', file)
            models.append(model_name)
            
            # Extract score based on metric
            if 'rouge' in metric:
                score = results.get('rouge', {}).get(metric, {}).get('f1', 0)
            elif metric == 'bleu':
                score = results.get('bleu', 0)
            else:
                score = 0
            
            scores.append(score)
    
    # Create comparison plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.bar(range(len(models)), scores, color='steelblue', edgecolor='navy')
    
    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, scores)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.4f}',
                ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel(f'{metric.upper()} F1 Score', fontsize=12)
    ax.set_title(f'Model Comparison - {metric.upper()}', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.split('/')[-1] for m in models], rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'model_comparison_{metric}.png', dpi=300, bbox_inches='tight')
    print(f'Model comparison saved to model_comparison_{metric}.png')
    plt.close()


def create_summary_analysis_report(predictions: List[str], references: List[str], documents: List[str],
                                   output_file: str = 'summary_analysis.txt'):
    """
    Create a detailed analysis report of summaries
    
    Args:
        predictions: Generated summaries
        references: Reference summaries
        documents: Source documents
        output_file: Path to save the report
    """
    report = []
    report.append("="*70)
    report.append("SUMMARY ANALYSIS REPORT")
    report.append("="*70)
    
    # Length statistics
    pred_lengths = [len(p.split()) for p in predictions]
    ref_lengths = [len(r.split()) for r in references]
    doc_lengths = [len(d.split()) for d in documents]
    
    report.append("\n--- Length Statistics ---")
    report.append(f"Predictions:")
    report.append(f"  Mean: {np.mean(pred_lengths):.2f} words")
    report.append(f"  Std:  {np.std(pred_lengths):.2f} words")
    report.append(f"  Min:  {np.min(pred_lengths)} words")
    report.append(f"  Max:  {np.max(pred_lengths)} words")
    
    report.append(f"\nReferences:")
    report.append(f"  Mean: {np.mean(ref_lengths):.2f} words")
    report.append(f"  Std:  {np.std(ref_lengths):.2f} words")
    report.append(f"  Min:  {np.min(ref_lengths)} words")
    report.append(f"  Max:  {np.max(ref_lengths)} words")
    
    report.append(f"\nDocuments:")
    report.append(f"  Mean: {np.mean(doc_lengths):.2f} words")
    report.append(f"  Std:  {np.std(doc_lengths):.2f} words")
    
    # Compression ratios
    compression_ratios = [len(p.split()) / len(d.split()) 
                          for p, d in zip(predictions, documents)]
    
    report.append("\n--- Compression Ratios ---")
    report.append(f"  Mean: {np.mean(compression_ratios):.4f}")
    report.append(f"  Std:  {np.std(compression_ratios):.4f}")
    
    # Sample summaries
    report.append("\n--- Sample Summaries ---")
    num_samples = min(3, len(predictions))
    for i in range(num_samples):
        report.append(f"\nSample {i+1}:")
        report.append(f"Document (first 100 chars): {documents[i][:100]}...")
        report.append(f"Reference: {references[i]}")
        report.append(f"Prediction: {predictions[i]}")
        report.append("-" * 70)
    
    # Save report
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f'Summary analysis report saved to {output_file}')


if __name__ == '__main__':
    # Example usage - these would be called after training/inference
    print("Visualization utilities loaded.")
    print("Use the functions to visualize training results and analyze model outputs.")
