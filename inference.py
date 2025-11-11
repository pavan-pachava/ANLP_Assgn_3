"""
Inference script for baseline models (BART) and finetuned models
"""
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import load_dataset
from tqdm import tqdm
import json
from typing import List, Dict


class InferenceEngine:
    """Handles inference for summarization models"""
    def __init__(self, model_name: str, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f'Loading model: {model_name}')
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
    def generate_summary(
        self,
        document: str,
        max_length: int = 128,
        min_length: int = 10,
        num_beams: int = 4,
        length_penalty: float = 2.0,
        early_stopping: bool = True
    ) -> str:
        """Generate summary for a single document"""
        inputs = self.tokenizer(
            document,
            max_length=1024,
            truncation=True,
            return_tensors='pt'
        ).to(self.device)
        
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs['input_ids'],
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                early_stopping=early_stopping
            )
        
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary
    
    def generate_summaries_batch(
        self,
        documents: List[str],
        batch_size: int = 8,
        max_length: int = 128,
        **kwargs
    ) -> List[str]:
        """Generate summaries for multiple documents"""
        summaries = []
        
        for i in tqdm(range(0, len(documents), batch_size), desc='Generating summaries'):
            batch_docs = documents[i:i+batch_size]
            
            inputs = self.tokenizer(
                batch_docs,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors='pt'
            ).to(self.device)
            
            with torch.no_grad():
                summary_ids = self.model.generate(
                    inputs['input_ids'],
                    max_length=max_length,
                    **kwargs
                )
            
            batch_summaries = [
                self.tokenizer.decode(ids, skip_special_tokens=True)
                for ids in summary_ids
            ]
            summaries.extend(batch_summaries)
        
        return summaries


def run_baseline_inference():
    """Run inference with BART baseline"""
    print('Running BART baseline inference...')
    
    # Load dataset
    dataset = load_dataset('EdinburghNLP/xsum', split='test')
    
    # Initialize inference engine
    engine = InferenceEngine('facebook/bart-large-xsum')
    
    # Get documents
    documents = [item['document'] for item in dataset]
    references = [item['summary'] for item in dataset]
    
    # Generate summaries
    predictions = engine.generate_summaries_batch(
        documents,
        batch_size=8,
        max_length=128,
        min_length=10,
        num_beams=4,
        length_penalty=2.0,
        early_stopping=True
    )
    
    # Save results
    results = {
        'model': 'facebook/bart-large-xsum',
        'predictions': predictions,
        'references': references
    }
    
    with open('bart_baseline_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f'Generated {len(predictions)} summaries')
    print('Results saved to bart_baseline_results.json')
    
    # Print sample
    print('\nSample prediction:')
    print(f'Document: {documents[0][:200]}...')
    print(f'Reference: {references[0]}')
    print(f'Prediction: {predictions[0]}')


def run_finetuned_inference(model_path: str, model_type: str = 'encoder_decoder'):
    """Run inference with finetuned model"""
    print(f'Running inference with finetuned model: {model_path}')
    
    # Load dataset
    dataset = load_dataset('EdinburghNLP/xsum', split='test')
    
    # Initialize inference engine
    engine = InferenceEngine(model_path)
    
    # Get documents
    documents = [item['document'] for item in dataset]
    references = [item['summary'] for item in dataset]
    
    # Generate summaries
    predictions = engine.generate_summaries_batch(
        documents,
        batch_size=8,
        max_length=128,
        min_length=10,
        num_beams=4,
        length_penalty=2.0,
        early_stopping=True
    )
    
    # Save results
    results = {
        'model': model_path,
        'model_type': model_type,
        'predictions': predictions,
        'references': references
    }
    
    output_file = f'{model_type}_finetuned_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f'Generated {len(predictions)} summaries')
    print(f'Results saved to {output_file}')


def run_instruction_tuned_inference(model_path: str):
    """Run inference with instruction-tuned model"""
    print(f'Running inference with instruction-tuned model: {model_path}')
    
    # Load dataset
    dataset = load_dataset('EdinburghNLP/xsum', split='test')
    
    # Initialize tokenizer and model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
    model.eval()
    
    predictions = []
    documents = [item['document'] for item in dataset]
    references = [item['summary'] for item in dataset]
    
    # Instruction template
    instruction = "Summarize the following news article in one sentence:\n\n"
    
    for doc in tqdm(documents, desc='Generating summaries'):
        prompt = instruction + doc
        
        inputs = tokenizer(
            prompt,
            max_length=1024,
            truncation=True,
            return_tensors='pt'
        ).to(device)
        
        with torch.no_grad():
            summary_ids = model.generate(
                inputs['input_ids'],
                max_length=128,
                min_length=10,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True
            )
        
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        predictions.append(summary)
    
    # Save results
    results = {
        'model': model_path,
        'model_type': 'instruction_tuned',
        'predictions': predictions,
        'references': references
    }
    
    with open('instruction_tuned_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f'Generated {len(predictions)} summaries')
    print('Results saved to instruction_tuned_results.json')


if __name__ == '__main__':
    # Run baseline inference
    run_baseline_inference()
    
    # For finetuned models, uncomment and provide model paths:
    # run_finetuned_inference('path/to/finetuned/model', 'encoder_decoder')
    # run_instruction_tuned_inference('path/to/instruction/model')
