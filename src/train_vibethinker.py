#!/usr/bin/env python3
"""
VibeThinker-1.5B Fine-Tuning Script
AetherPro Technologies LLC - "The Cory Method Injection"

This script fine-tunes VibeThinker-1.5B on systematic reasoning and domain knowledge
using QLoRA with aggressive monitoring to prevent overtraining.
"""

import os
import sys
import json
import torch
from dataclasses import dataclass, field
from typing import Optional, Dict, List
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import numpy as np

# ============================================================================
# Configuration
# ============================================================================

MODEL_NAME = "/home/ubuntu/models/VibeThinker-1.5B"  # UPDATE THIS
OUTPUT_DIR = "./vibethinker-cory-method"
TRAIN_FILE = "./datasets/training_data.jsonl"
VAL_FILE = "./datasets/validation_data.jsonl"

# VibeThinker-specific settings
MAX_SEQ_LENGTH = 4096
LORA_R = 8
LORA_ALPHA = 8
LORA_DROPOUT = 0.05
LEARNING_RATE = 1e-4
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 32
NUM_EPOCHS = 1  # CRITICAL: Only 1 epoch, evaluate then continue if needed

# Test prompts to validate reasoning preservation
TEST_PROMPTS = {
    "math": "Solve: If f(x) = x^2 + 2x + 1 and g(x) = 2x - 3, what is f(g(2))?",
    "debugging": "My API returns 502 errors randomly under load. How do I debug this systematically?",
    "aetherpro": "Explain how n8n workflow automation differs from traditional scripting for business processes."
}

# ============================================================================
# Model Setup
# ============================================================================

def setup_model_and_tokenizer():
    """Initialize VibeThinker with 4-bit quantization and LoRA"""
    
    print("🔧 Loading VibeThinker-1.5B with 4-bit quantization...")
    
    # BitsAndBytes config for 4-bit training
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        padding_side="right",
    )
    
    # Ensure tokenizer has pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
    
    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # LoRA config - SMALL ranks for small model
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, tokenizer

# ============================================================================
# Dataset Preparation
# ============================================================================

def prepare_datasets(tokenizer):
    """Load and prepare training datasets"""
    
    print("📚 Loading datasets...")
    
    # Load datasets
    dataset = load_dataset(
        "json",
        data_files={
            "train": TRAIN_FILE,
            "validation": VAL_FILE
        }
    )
    
    print(f"Training samples: {len(dataset['train'])}")
    print(f"Validation samples: {len(dataset['validation'])}")
    
    # Tokenization function
    def tokenize_function(examples):
        # VibeThinker uses ChatML format
        texts = []
        for messages in examples.get("messages", []):
            # Convert to ChatML format
            chat_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(chat_text)
        
        # Tokenize
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,
            return_tensors=None,
        )
        
        # Add labels for causal LM
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    # Tokenize datasets
    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing datasets",
    )
    
    return tokenized_datasets

# ============================================================================
# Training Monitoring
# ============================================================================

class ReasoningValidationCallback(TrainerCallback):
    """Custom callback to validate reasoning quality during training"""
    
    def __init__(self, model, tokenizer, test_prompts):
        self.model = model
        self.tokenizer = tokenizer
        self.test_prompts = test_prompts
        self.best_score = float('inf')
    
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Run reasoning tests after each evaluation"""
        
        print("\n" + "="*80)
        print("🧠 REASONING VALIDATION CHECK")
        print("="*80)
        
        self.model.eval()
        
        for task, prompt in self.test_prompts.items():
            print(f"\n[{task.upper()}]")
            print(f"Prompt: {prompt}")
            
            # Generate response
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.6,
                    top_p=0.95,
                    do_sample=True,
                )
            
            response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            print(f"Response: {response[:300]}...")
            print("-" * 80)
        
        self.model.train()
        print("="*80 + "\n")
        
        # Track if model is degrading
        if metrics and 'eval_loss' in metrics:
            if metrics['eval_loss'] > self.best_score * 1.5:
                print("⚠️  WARNING: Loss increased significantly - consider stopping training")
            elif metrics['eval_loss'] < self.best_score:
                self.best_score = metrics['eval_loss']
                print(f"✅ New best eval loss: {self.best_score:.4f}")

# ============================================================================
# Training Setup
# ============================================================================

def train():
    """Main training function"""
    
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║  VibeThinker-1.5B Fine-Tuning: "The Cory Method Injection"         ║
    ║  AetherPro Technologies LLC                                        ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Setup
    model, tokenizer = setup_model_and_tokenizer()
    datasets = prepare_datasets(tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_steps=50,
        eval_steps=50,
        evaluation_strategy="steps",
        save_strategy="steps",
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=0.3,
        group_by_length=True,
        dataloader_num_workers=4,
        report_to="tensorboard",
        logging_dir="./logs",
    )
    
    # Initialize trainer with callbacks
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        tokenizer=tokenizer,
        callbacks=[
            ReasoningValidationCallback(model, tokenizer, TEST_PROMPTS),
            EarlyStoppingCallback(early_stopping_patience=3),
        ],
    )
    
    # Train
    print("\n🚀 Starting training...")
    print(f"Effective batch size: {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"Total training steps: ~{len(datasets['train']) // (BATCH_SIZE * GRAD_ACCUM_STEPS) * NUM_EPOCHS}")
    print(f"Evaluation every {training_args.eval_steps} steps")
    print("\n⚠️  CRITICAL: Watch for reasoning quality degradation!")
    print("If model starts producing worse outputs, STOP immediately.\n")
    
    trainer.train()
    
    # Save final model
    print("\n💾 Saving final model...")
    trainer.save_model(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")
    
    print("\n✅ Training complete!")
    print(f"Model saved to: {OUTPUT_DIR}/final")
    print("\nNext steps:")
    print("1. Test on math problems to verify base reasoning preserved")
    print("2. Test on debugging tasks to verify new capabilities")
    print("3. If quality is good, consider Phase 2 training with more domain data")
    print("4. Deploy via vLLM on your L40S-180")

# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("❌ CUDA not available! This script requires GPU.")
        sys.exit(1)
    
    print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")
    
    train()
