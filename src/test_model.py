#!/usr/bin/env python3
"""
VibeThinker Fine-Tuned Model Testing Script
Tests model on diverse tasks to validate training quality
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import json

# ============================================================================
# Configuration
# ============================================================================

BASE_MODEL = "./models/VibeThinker-1.5B"
FINETUNED_MODEL = "./vibethinker-cory-method/final"

# Test prompts covering different capabilities
TEST_PROMPTS = {
    "math_reasoning": {
        "prompt": "Solve step by step: If f(x) = 2x² + 3x - 5 and g(x) = x + 2, find f(g(3)).",
        "expected_pattern": ["step", "substitute", "calculate"],
        "category": "Base Reasoning (AIME-level)"
    },
    
    "algorithm": {
        "prompt": "Write an efficient algorithm to find the longest increasing subsequence in an array.",
        "expected_pattern": ["dynamic programming", "O(n", "array"],
        "category": "Base Coding"
    },
    
    "debugging_systematic": {
        "prompt": "My WebSocket connection works but messages aren't updating the UI. Debug this systematically.",
        "expected_pattern": ["step", "isolate", "check", "test"],
        "category": "Systematic Debugging (New)"
    },
    
    "debugging_electrical": {
        "prompt": "My API is returning 502 errors under load. How do I debug this like troubleshooting a circuit?",
        "expected_pattern": ["voltage", "resistance", "measure", "systematic"],
        "category": "Electrical Analogy (New)"
    },
    
    "aetherpro_knowledge": {
        "prompt": "Explain the advantages of n8n for workflow automation compared to custom scripts.",
        "expected_pattern": ["visual", "no-code", "maintainable"],
        "category": "AetherPro Domain (New)"
    },
    
    "first_principles": {
        "prompt": "Design a distributed AI inference system from first principles.",
        "expected_pattern": ["load", "latency", "failure", "scale"],
        "category": "First Principles Engineering (New)"
    }
}

# ============================================================================
# Model Loading
# ============================================================================

def load_model(model_path: str, is_finetuned: bool = False):
    """Load base model or fine-tuned model"""
    
    print(f"Loading {'fine-tuned' if is_finetuned else 'base'} model from {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL if not is_finetuned else model_path,
        trust_remote_code=True
    )
    
    if is_finetuned:
        # Load base model + LoRA adapter
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, model_path)
        model = model.merge_and_unload()  # Merge for faster inference
    else:
        # Load base model only
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    
    model.eval()
    return model, tokenizer

# ============================================================================
# Generation
# ============================================================================

def generate_response(model, tokenizer, prompt: str, max_tokens: int = 1024) -> str:
    """Generate response from model"""
    
    # Format as chat
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.6,
            top_p=0.95,
            do_sample=True,
        )
    
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    
    return response

# ============================================================================
# Quality Assessment
# ============================================================================

def assess_response(response: str, expected_patterns: list) -> dict:
    """Simple quality assessment based on expected patterns"""
    
    response_lower = response.lower()
    
    matches = []
    for pattern in expected_patterns:
        if pattern.lower() in response_lower:
            matches.append(pattern)
    
    score = len(matches) / len(expected_patterns) if expected_patterns else 0
    
    return {
        "score": score,
        "matched_patterns": matches,
        "total_patterns": len(expected_patterns),
        "response_length": len(response),
    }

# ============================================================================
# Testing
# ============================================================================

def run_tests(model, tokenizer, model_name: str) -> dict:
    """Run all tests and return results"""
    
    print(f"\n{'='*80}")
    print(f"Testing: {model_name}")
    print(f"{'='*80}\n")
    
    results = {}
    
    for test_id, test_config in TEST_PROMPTS.items():
        print(f"[{test_config['category']}]")
        print(f"Prompt: {test_config['prompt'][:100]}...")
        
        # Generate response
        response = generate_response(model, tokenizer, test_config['prompt'])
        
        # Assess quality
        assessment = assess_response(response, test_config['expected_pattern'])
        
        print(f"Response length: {assessment['response_length']} chars")
        print(f"Pattern match: {assessment['matched_patterns']}")
        print(f"Score: {assessment['score']:.2%}")
        print(f"\nResponse preview:")
        print(response[:500])
        print(f"\n{'-'*80}\n")
        
        results[test_id] = {
            "category": test_config['category'],
            "prompt": test_config['prompt'],
            "response": response,
            "assessment": assessment
        }
    
    return results

# ============================================================================
# Comparison Report
# ============================================================================

def generate_comparison_report(base_results: dict, finetuned_results: dict):
    """Generate comparison report between base and fine-tuned models"""
    
    print("\n" + "="*80)
    print("COMPARISON REPORT: Base vs Fine-Tuned")
    print("="*80 + "\n")
    
    # Calculate average scores by category
    categories = {}
    
    for test_id in base_results:
        category = base_results[test_id]['category']
        if category not in categories:
            categories[category] = {"base": [], "finetuned": []}
        
        categories[category]["base"].append(base_results[test_id]['assessment']['score'])
        categories[category]["finetuned"].append(finetuned_results[test_id]['assessment']['score'])
    
    print("Category Performance:")
    print("-" * 80)
    
    for category, scores in categories.items():
        base_avg = sum(scores["base"]) / len(scores["base"])
        ft_avg = sum(scores["finetuned"]) / len(scores["finetuned"])
        delta = ft_avg - base_avg
        
        status = "✅ IMPROVED" if delta > 0.1 else "⚠️  DEGRADED" if delta < -0.1 else "➡️  STABLE"
        
        print(f"{category:40s}: Base={base_avg:.2%}  FT={ft_avg:.2%}  Δ={delta:+.2%}  {status}")
    
    print("\n" + "="*80 + "\n")
    
    # Key insights
    print("Key Insights:")
    print("-" * 80)
    
    # Check if base reasoning preserved
    base_reasoning_delta = 0
    new_capability_delta = 0
    
    for test_id, result in finetuned_results.items():
        category = result['category']
        base_score = base_results[test_id]['assessment']['score']
        ft_score = result['assessment']['score']
        
        if "Base" in category or "AIME" in category:
            base_reasoning_delta += (ft_score - base_score)
        elif "New" in category:
            new_capability_delta += (ft_score - base_score)
    
    if base_reasoning_delta >= -0.1:
        print("✅ Base reasoning PRESERVED (math/coding capability maintained)")
    else:
        print("❌ Base reasoning DEGRADED (model may have been overtrained)")
    
    if new_capability_delta > 0.2:
        print("✅ New capabilities ACQUIRED (systematic debugging, domain knowledge)")
    else:
        print("⚠️  New capabilities LIMITED (may need more training)")
    
    print("\n" + "="*80 + "\n")

# ============================================================================
# Main
# ============================================================================

def main():
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║  VibeThinker Fine-Tuning Validation                                ║
    ║  Comparing base model vs fine-tuned model                          ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Check CUDA
    if not torch.cuda.is_available():
        print("❌ CUDA not available. GPU required for testing.")
        return
    
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}\n")
    
    # Load base model
    print("=" * 80)
    print("STEP 1: Testing Base Model")
    print("=" * 80)
    base_model, base_tokenizer = load_model(BASE_MODEL, is_finetuned=False)
    base_results = run_tests(base_model, base_tokenizer, "VibeThinker-1.5B (Base)")
    
    # Free memory
    del base_model
    torch.cuda.empty_cache()
    
    # Load fine-tuned model
    print("\n" + "=" * 80)
    print("STEP 2: Testing Fine-Tuned Model")
    print("=" * 80)
    ft_model, ft_tokenizer = load_model(FINETUNED_MODEL, is_finetuned=True)
    ft_results = run_tests(ft_model, ft_tokenizer, "VibeThinker-1.5B (Fine-Tuned)")
    
    # Generate comparison
    generate_comparison_report(base_results, ft_results)
    
    # Save results
    with open("test_results.json", 'w') as f:
        json.dump({
            "base": base_results,
            "finetuned": ft_results
        }, f, indent=2)
    
    print("📄 Detailed results saved to: test_results.json")

if __name__ == "__main__":
    main()
