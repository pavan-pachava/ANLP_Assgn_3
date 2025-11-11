"""
Main execution script for running all tasks
"""
import json
import sys
from evaluation import evaluate_predictions, print_evaluation_results


def task1_bart_inference():
    """Task 1: Run inference with BART baseline"""
    print("\n" + "="*70)
    print("TASK 1: BART Baseline Inference")
    print("="*70)
    
    from inference import run_baseline_inference
    run_baseline_inference()
    
    # Load and evaluate results
    with open('bart_baseline_results.json', 'r') as f:
        results = json.load(f)
    
    predictions = results['predictions']
    references = results['references']
    
    # Evaluate
    from datasets import load_dataset
    dataset = load_dataset('EdinburghNLP/xsum', split='test')
    documents = [item['document'] for item in dataset]
    
    eval_results = evaluate_predictions(predictions, references, documents)
    print_evaluation_results(eval_results)
    
    # Save evaluation
    with open('bart_baseline_evaluation.json', 'w') as f:
        json.dump(eval_results, f, indent=2)


def task2_finetune_encoder_decoder():
    """Task 2: Fine-tune encoder-decoder model"""
    print("\n" + "="*70)
    print("TASK 2: Fine-tune Encoder-Decoder Model")
    print("="*70)
    
    from finetune import finetune_encoder_decoder
    
    # Choose one model from the allowed list
    model_name = 'google/pegasus-large'  # or t5-large, t5-base
    
    finetune_encoder_decoder(
        model_name=model_name,
        batch_size=4,
        learning_rate=5e-5,
        num_epochs=3
    )


def task3_finetune_instruction():
    """Task 3: Instruction-tune model"""
    print("\n" + "="*70)
    print("TASK 3: Instruction-tune Model")
    print("="*70)
    
    from finetune import finetune_instruction_model
    
    # Choose one instruction model from the allowed list
    model_name = 'meta-llama/Llama-3.2-1B-Instruct'  # or Llama-3.2-3B-Instruct, Qwen2.5-3B-Instruct
    
    finetune_instruction_model(
        model_name=model_name,
        batch_size=4,
        learning_rate=5e-5,
        num_epochs=3
    )


def task4_moe_transformer():
    """Task 4: Implement and train MoE Transformer"""
    print("\n" + "="*70)
    print("TASK 4: MoE Transformer from Scratch")
    print("="*70)
    
    from train import main as train_moe
    
    print("Training MoE model with Top-k routing...")
    train_moe()


def task5_inference_finetuned():
    """Task 5: Run inference on finetuned models"""
    print("\n" + "="*70)
    print("TASK 5: Inference on Fine-tuned Models")
    print("="*70)
    
    # This requires the models to be trained first
    # Provide paths to your trained models
    
    print("Note: Update the model paths in inference.py to your trained models")
    print("Then uncomment the appropriate lines in inference.py")


def task6_visualize_experts():
    """Task 6: Visualize expert usage over time"""
    print("\n" + "="*70)
    print("TASK 6: Visualize Expert Usage")
    print("="*70)
    
    from visualization import visualize_expert_usage, visualize_training_curves
    
    # Visualize MoE training
    history_file = './checkpoints/history.json'
    
    try:
        visualize_training_curves(history_file, 'moe_training_curves.png')
        visualize_expert_usage(history_file, 'moe_expert_usage.png')
        print("Visualizations created successfully!")
    except FileNotFoundError:
        print(f"History file not found: {history_file}")
        print("Train the MoE model first (Task 4)")


def run_all_tasks():
    """Run all tasks in sequence"""
    print("\n" + "="*70)
    print("RUNNING ALL TASKS")
    print("="*70)
    
    try:
        # Task 1: BART Baseline
        task1_bart_inference()
        
        # Task 2: Fine-tune Encoder-Decoder
        print("\n\nWARNING: Task 2 requires significant compute resources")
        response = input("Continue with fine-tuning? (y/n): ")
        if response.lower() == 'y':
            task2_finetune_encoder_decoder()
        
        # Task 3: Instruction-tune
        print("\n\nWARNING: Task 3 requires significant compute resources")
        response = input("Continue with instruction tuning? (y/n): ")
        if response.lower() == 'y':
            task3_finetune_instruction()
        
        # Task 4: MoE Transformer
        print("\n\nWARNING: Task 4 requires significant compute resources")
        response = input("Continue with MoE training? (y/n): ")
        if response.lower() == 'y':
            task4_moe_transformer()
        
        # Task 6: Visualizations (if training completed)
        task6_visualize_experts()
        
        print("\n" + "="*70)
        print("ALL TASKS COMPLETED!")
        print("="*70)
        
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run ANLP Assignment 3 Tasks')
    parser.add_argument('--task', type=str, choices=['1', '2', '3', '4', '5', '6', 'all'],
                        help='Which task to run (or "all" for all tasks)')
    
    args = parser.parse_args()
    
    if args.task == '1':
        task1_bart_inference()
    elif args.task == '2':
        task2_finetune_encoder_decoder()
    elif args.task == '3':
        task3_finetune_instruction()
    elif args.task == '4':
        task4_moe_transformer()
    elif args.task == '5':
        task5_inference_finetuned()
    elif args.task == '6':
        task6_visualize_experts()
    elif args.task == 'all':
        run_all_tasks()
    else:
        print("Usage: python main.py --task [1|2|3|4|5|6|all]")
        print("\nTasks:")
        print("  1: BART baseline inference")
        print("  2: Fine-tune encoder-decoder model")
        print("  3: Instruction-tune model")
        print("  4: Train MoE Transformer")
        print("  5: Run inference on fine-tuned models")
        print("  6: Visualize expert usage")
        print("  all: Run all tasks")


if __name__ == '__main__':
    main()
