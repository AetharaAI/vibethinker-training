#!/usr/bin/env python3
"""
Dataset Preparation for VibeThinker-1.5B Fine-Tuning
Converts Cory's debugging methodology + AetherPro knowledge into training format

This script:
1. Loads your raw datasets
2. Converts to ChatML format for VibeThinker
3. Adds systematic reasoning patterns
4. Splits train/validation
5. Quality filters examples
"""

import json
import random
from pathlib import Path
from typing import List, Dict
from collections import defaultdict

# ============================================================================
# Configuration
# ============================================================================

DATASETS_DIR = Path("./datasets")
OUTPUT_DIR = Path("./datasets")
RAW_DATA_DIR = Path("/mnt/user-data/uploads")

# Dataset mixing ratios for Phase 1
DATASET_MIX = {
    "mix_it_up": 0.40,       # System-level intelligence & first-principles (CRITICAL)
    "debugging": 0.30,        # Systematic debugging methodology
    "aetherpro": 0.15,        # Domain knowledge
    "automation": 0.10,       # Practical applications
    "tool_use": 0.05,         # Tool reasoning
}

VAL_SPLIT = 0.1  # 10% for validation

# ============================================================================
# ChatML Format Conversion
# ============================================================================

def convert_to_chatml(messages: List[Dict]) -> Dict:
    """
    Convert standard message format to VibeThinker's ChatML format
    
    VibeThinker expects:
    {
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ]
    }
    """
    return {"messages": messages}

# ============================================================================
# Debugging Dataset Processing
# ============================================================================

def generate_debugging_examples() -> List[Dict]:
    """
    Generate systematic debugging examples from Cory's methodology
    
    These examples teach:
    - Systematic isolation approach
    - Electrical engineering analogies
    - Step-by-step diagnosis
    - Concrete fixes with code
    """
    
    examples = []
    
    # Template patterns from Cory's methodology
    debugging_templates = [
        {
            "problem": "WebSocket connection established but messages not appearing in UI",
            "category": "websocket_frontend",
            "systematic_approach": [
                "Test WebSocket connection (browser DevTools)",
                "Verify messages received (onmessage handler)",
                "Check state management (React/Vue state update)",
                "Verify UI rendering (component re-render)",
                "Check message filtering/routing logic"
            ],
            "electrical_analogy": "Like checking voltage at each point in a circuit - test each stage until you find where the signal stops flowing",
            "solution": "Added console.log in onmessage handler - messages arriving but setState() not triggering re-render. Fixed by ensuring state update with new object reference."
        },
        {
            "problem": "vLLM returning 502 Bad Gateway errors randomly",
            "category": "infrastructure_timeout",
            "systematic_approach": [
                "Reproduce: Load test to trigger 502s",
                "Check vLLM logs for errors/timeouts",
                "Check nginx error logs",
                "Test vLLM directly (bypass nginx)",
                "Monitor request duration patterns",
                "Identify correlation: 502s on long-running requests"
            ],
            "electrical_analogy": "Like a breaker tripping under load - need to measure current draw (request duration) to find what's exceeding capacity",
            "solution": "nginx proxy_read_timeout was 60s, vLLM inference taking 90s+ on complex prompts. Increased timeout to 300s + optimized vLLM batching."
        },
        {
            "problem": "Database queries slow under concurrent load",
            "category": "database_performance",
            "systematic_approach": [
                "Measure: Add timing logs to all queries",
                "Identify bottleneck query",
                "Check EXPLAIN ANALYZE output",
                "Look for missing indexes",
                "Check for N+1 query patterns",
                "Verify connection pool settings"
            ],
            "electrical_analogy": "High resistance in circuit causing voltage drop under load - find the resistive component (slow query) and reduce resistance (add index)",
            "solution": "Found N+1 query pattern in conversation listing. Changed to single JOIN query with eager loading. Latency dropped from 2000ms to 45ms."
        },
    ]
    
    for template in debugging_templates:
        # Create thinking trace
        thinking = "<think>\n"
        thinking += f"Systematic debugging for: {template['problem']}\n\n"
        thinking += "Step-by-step isolation:\n"
        for i, step in enumerate(template['systematic_approach'], 1):
            thinking += f"{i}. {step}\n"
        thinking += f"\nElectrical analogy:\n{template['electrical_analogy']}\n"
        thinking += "</think>"
        
        # Create assistant response with thinking + solution
        assistant_content = f"{thinking}\n\n{template['solution']}"
        
        example = convert_to_chatml([
            {
                "role": "system",
                "content": "You are Apriel, an AI model trained in systematic debugging and first-principles engineering. You approach problems like an electrical engineer troubleshooting circuits - systematic isolation, measurement, and targeted fixes."
            },
            {
                "role": "user",
                "content": f"I'm having this issue: {template['problem']}. How do I debug it?"
            },
            {
                "role": "assistant",
                "content": assistant_content
            }
        ])
        
        examples.append(example)
    
    return examples

# ============================================================================
# AetherPro Knowledge Processing
# ============================================================================

def load_aetherpro_examples() -> List[Dict]:
    """Load AetherPro-specific knowledge examples"""
    
    examples = []
    
    # Load automation dataset
    automation_file = RAW_DATA_DIR / "automation-real-world-dataset.json"
    if automation_file.exists():
        with open(automation_file) as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "messages" in data:
                        examples.append(data)
                except json.JSONDecodeError:
                    continue
    
    return examples

# ============================================================================
# Mix It Up Dataset (System-Level Intelligence)
# ============================================================================

def load_mix_it_up_examples() -> List[Dict]:
    """Load the mix_it_up dataset - system-level intelligence patterns"""
    
    examples = []
    
    mix_it_up_file = RAW_DATA_DIR / "mix_it_up.json"
    if mix_it_up_file.exists():
        print("  Loading mix_it_up (system-level intelligence)...")
        with open(mix_it_up_file) as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "messages" in data:
                        examples.append(data)
                except json.JSONDecodeError:
                    continue
    
    return examples

def load_tool_use_examples() -> List[Dict]:
    """Load tool-use reasoning examples"""
    
    examples = []
    
    tool_use_file = RAW_DATA_DIR / "tool-use-reason-act-dataset.jsonl"
    if tool_use_file.exists():
        with open(tool_use_file) as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "messages" in data:
                        examples.append(data)
                except json.JSONDecodeError:
                    continue
    
    return examples

def load_optimized_examples() -> List[Dict]:
    """Load optimized dataset examples"""
    
    examples = []
    
    optimized_file = RAW_DATA_DIR / "optimized_dataset.jsonl"
    if optimized_file.exists():
        with open(optimized_file) as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "messages" in data:
                        examples.append(data)
                except json.JSONDecodeError:
                    continue
    
    return examples

# ============================================================================
# Dataset Assembly
# ============================================================================

def assemble_training_dataset() -> tuple[List[Dict], List[Dict]]:
    """
    Assemble complete training dataset from all sources
    Returns: (train_examples, val_examples)
    """
    
    print("🔨 Assembling training dataset...")
    
    all_examples = []
    
    # Add mix_it_up examples (CRITICAL - system-level intelligence)
    print("  Adding mix_it_up (system-level intelligence)...")
    mix_it_up_examples = load_mix_it_up_examples()
    all_examples.extend(mix_it_up_examples)
    print(f"    ✓ {len(mix_it_up_examples)} system intelligence examples")
    
    # Add debugging examples
    print("  Adding debugging methodology...")
    debugging_examples = generate_debugging_examples()
    all_examples.extend(debugging_examples)
    print(f"    ✓ {len(debugging_examples)} debugging examples")
    
    # Add AetherPro examples
    print("  Adding AetherPro knowledge...")
    aetherpro_examples = load_aetherpro_examples()
    all_examples.extend(aetherpro_examples)
    print(f"    ✓ {len(aetherpro_examples)} AetherPro examples")
    
    # Add tool use examples
    print("  Adding tool-use reasoning...")
    tool_use_examples = load_tool_use_examples()
    all_examples.extend(tool_use_examples)
    print(f"    ✓ {len(tool_use_examples)} tool-use examples")
    
    # Add optimized examples
    print("  Adding optimized examples...")
    optimized_examples = load_optimized_examples()
    all_examples.extend(optimized_examples)
    print(f"    ✓ {len(optimized_examples)} optimized examples")
    
    # Shuffle
    random.shuffle(all_examples)
    
    # Split train/val
    split_idx = int(len(all_examples) * (1 - VAL_SPLIT))
    train_examples = all_examples[:split_idx]
    val_examples = all_examples[split_idx:]
    
    print(f"\n📊 Dataset Statistics:")
    print(f"  Total examples: {len(all_examples)}")
    print(f"  Training: {len(train_examples)}")
    print(f"  Validation: {len(val_examples)}")
    
    return train_examples, val_examples

# ============================================================================
# Quality Filtering
# ============================================================================

def quality_filter(example: Dict) -> bool:
    """
    Filter out low-quality examples
    
    Criteria:
    - Must have messages field
    - Must have at least user + assistant
    - Assistant response must be substantial (>50 chars)
    """
    
    if "messages" not in example:
        return False
    
    messages = example["messages"]
    
    if len(messages) < 2:
        return False
    
    # Check for assistant response
    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    if not assistant_msgs:
        return False
    
    # Check response length
    content = assistant_msgs[-1].get("content", "")
    if len(content) < 50:
        return False
    
    return True

# ============================================================================
# Export Functions
# ============================================================================

def export_dataset(examples: List[Dict], output_file: Path):
    """Export dataset to JSONL format"""
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')
    
    print(f"  ✓ Exported {len(examples)} examples to {output_file}")

def generate_dataset_report(train_examples: List[Dict], val_examples: List[Dict]):
    """Generate human-readable dataset report"""
    
    report = []
    report.append("=" * 80)
    report.append("VIBETHINKER TRAINING DATASET REPORT")
    report.append("=" * 80)
    report.append("")
    report.append(f"Total Training Examples: {len(train_examples)}")
    report.append(f"Total Validation Examples: {len(val_examples)}")
    report.append("")
    
    # Category breakdown
    categories = defaultdict(int)
    for example in train_examples:
        # Try to infer category from system message
        if "messages" in example and len(example["messages"]) > 0:
            system_msg = example["messages"][0].get("content", "")
            if "debugging" in system_msg.lower():
                categories["debugging"] += 1
            elif "aether" in system_msg.lower():
                categories["aetherpro"] += 1
            elif "automation" in system_msg.lower():
                categories["automation"] += 1
            else:
                categories["general"] += 1
    
    report.append("Training Set Breakdown:")
    for category, count in sorted(categories.items()):
        percentage = (count / len(train_examples)) * 100
        report.append(f"  {category:20s}: {count:4d} ({percentage:5.1f}%)")
    
    report.append("")
    report.append("Sample Examples:")
    report.append("-" * 80)
    
    for i, example in enumerate(train_examples[:3], 1):
        report.append(f"\nExample {i}:")
        if "messages" in example:
            for msg in example["messages"]:
                role = msg.get("role", "unknown")
                content = msg.get("content", "")[:200]
                report.append(f"  [{role}]: {content}...")
        report.append("-" * 80)
    
    report.append("")
    report.append("=" * 80)
    
    report_text = "\n".join(report)
    
    # Save report
    report_file = OUTPUT_DIR / "dataset_report.txt"
    with open(report_file, 'w') as f:
        f.write(report_text)
    
    print(f"\n{report_text}")
    print(f"\n📄 Full report saved to: {report_file}")

# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main dataset preparation pipeline"""
    
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║  VibeThinker-1.5B Dataset Preparation                              ║
    ║  Converting Cory's methodology to training format                  ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Assemble dataset
    train_examples, val_examples = assemble_training_dataset()
    
    # Quality filter
    print("\n🔍 Applying quality filters...")
    train_examples = [ex for ex in train_examples if quality_filter(ex)]
    val_examples = [ex for ex in val_examples if quality_filter(ex)]
    print(f"  ✓ Kept {len(train_examples)} training / {len(val_examples)} validation examples")
    
    # Export
    print("\n💾 Exporting datasets...")
    export_dataset(train_examples, OUTPUT_DIR / "training_data.jsonl")
    export_dataset(val_examples, OUTPUT_DIR / "validation_data.jsonl")
    
    # Generate report
    print("\n📊 Generating dataset report...")
    generate_dataset_report(train_examples, val_examples)
    
    print("\n✅ Dataset preparation complete!")
    print(f"\nDatasets ready at:")
    print(f"  - {OUTPUT_DIR / 'training_data.jsonl'}")
    print(f"  - {OUTPUT_DIR / 'validation_data.jsonl'}")
    print(f"\nNext step: Run training script")
    print(f"  python train_vibethinker.py")

if __name__ == "__main__":
    main()