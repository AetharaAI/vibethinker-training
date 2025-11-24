#!/usr/bin/env python3
"""
Emergency Rollback & Checkpoint Management
For when training goes wrong and you need to recover
"""

import os
import json
from pathlib import Path
from typing import List, Dict
import shutil

# ============================================================================
# Configuration
# ============================================================================

OUTPUT_DIR = Path("./vibethinker-cory-method")
BACKUP_DIR = Path("./vibethinker-backups")

# ============================================================================
# Checkpoint Discovery
# ============================================================================

def find_checkpoints() -> List[Dict]:
    """Find all training checkpoints with their metrics"""
    
    checkpoints = []
    
    if not OUTPUT_DIR.exists():
        print(f"❌ Output directory not found: {OUTPUT_DIR}")
        return checkpoints
    
    for checkpoint_dir in OUTPUT_DIR.glob("checkpoint-*"):
        if not checkpoint_dir.is_dir():
            continue
        
        # Extract step number
        step = int(checkpoint_dir.name.split("-")[-1])
        
        # Try to load trainer state
        trainer_state_file = checkpoint_dir / "trainer_state.json"
        metrics = {}
        
        if trainer_state_file.exists():
            try:
                with open(trainer_state_file) as f:
                    state = json.load(f)
                    
                    # Extract metrics from log history
                    if "log_history" in state:
                        for log in reversed(state["log_history"]):
                            if "eval_loss" in log:
                                metrics["eval_loss"] = log["eval_loss"]
                                break
                        
                        for log in reversed(state["log_history"]):
                            if "loss" in log and "eval_loss" not in log:
                                metrics["train_loss"] = log["loss"]
                                break
            except Exception as e:
                print(f"⚠️  Could not read trainer state for {checkpoint_dir.name}: {e}")
        
        checkpoints.append({
            "path": checkpoint_dir,
            "step": step,
            "metrics": metrics,
            "size_mb": sum(f.stat().st_size for f in checkpoint_dir.rglob("*")) / (1024 * 1024)
        })
    
    # Sort by step
    checkpoints.sort(key=lambda x: x["step"])
    
    return checkpoints

# ============================================================================
# Checkpoint Analysis
# ============================================================================

def analyze_checkpoints(checkpoints: List[Dict]):
    """Analyze checkpoint quality and recommend best checkpoint"""
    
    print("\n" + "="*80)
    print("CHECKPOINT ANALYSIS")
    print("="*80 + "\n")
    
    if not checkpoints:
        print("No checkpoints found.")
        return None
    
    print(f"Found {len(checkpoints)} checkpoints:\n")
    
    # Print table
    print(f"{'Step':>8} | {'Eval Loss':>12} | {'Train Loss':>12} | {'Size (MB)':>12} | {'Status'}")
    print("-" * 80)
    
    best_checkpoint = None
    best_eval_loss = float('inf')
    
    for ckpt in checkpoints:
        step = ckpt["step"]
        eval_loss = ckpt["metrics"].get("eval_loss", "N/A")
        train_loss = ckpt["metrics"].get("train_loss", "N/A")
        size = ckpt["size_mb"]
        
        status = ""
        
        # Track best checkpoint
        if isinstance(eval_loss, float):
            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                best_checkpoint = ckpt
                status = "✅ BEST"
            elif eval_loss > best_eval_loss * 1.2:
                status = "⚠️  DEGRADED"
        
        eval_str = f"{eval_loss:.6f}" if isinstance(eval_loss, float) else str(eval_loss)
        train_str = f"{train_loss:.6f}" if isinstance(train_loss, float) else str(train_loss)
        
        print(f"{step:>8} | {eval_str:>12} | {train_str:>12} | {size:>12.1f} | {status}")
    
    print("\n" + "="*80 + "\n")
    
    if best_checkpoint:
        print("RECOMMENDATION:")
        print(f"  Best checkpoint: {best_checkpoint['path'].name}")
        print(f"  Step: {best_checkpoint['step']}")
        print(f"  Eval loss: {best_checkpoint['metrics'].get('eval_loss', 'N/A')}")
        print(f"\n  This checkpoint had the lowest validation loss.")
    
    return best_checkpoint

# ============================================================================
# Rollback Operations
# ============================================================================

def rollback_to_checkpoint(checkpoint: Dict, backup_current: bool = True):
    """Rollback to a specific checkpoint"""
    
    print("\n" + "="*80)
    print("ROLLBACK OPERATION")
    print("="*80 + "\n")
    
    source_path = checkpoint["path"]
    final_path = OUTPUT_DIR / "final"
    
    print(f"Rolling back to: {source_path.name}")
    print(f"Target: {final_path}")
    
    # Backup current final if requested
    if backup_current and final_path.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        backup_path = BACKUP_DIR / f"final_backup_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
        
        print(f"\nBacking up current final to: {backup_path}")
        shutil.copytree(final_path, backup_path)
        print("✅ Backup complete")
    
    # Remove current final
    if final_path.exists():
        print(f"\nRemoving current final...")
        shutil.rmtree(final_path)
        print("✅ Removed")
    
    # Copy checkpoint to final
    print(f"\nCopying checkpoint to final...")
    shutil.copytree(source_path, final_path)
    print("✅ Copied")
    
    print("\n" + "="*80)
    print("✅ ROLLBACK COMPLETE")
    print("="*80)
    print(f"\nModel now at: {final_path}")
    print(f"Checkpoint step: {checkpoint['step']}")
    print("\nNext steps:")
    print("  1. Test model: python3 test_model.py")
    print("  2. Deploy: python3 deploy_vllm.py")

def delete_checkpoint(checkpoint: Dict):
    """Delete a checkpoint to free space"""
    
    path = checkpoint["path"]
    size_mb = checkpoint["size_mb"]
    
    confirm = input(f"\n⚠️  Delete {path.name} ({size_mb:.1f} MB)? [y/N]: ")
    
    if confirm.lower() == 'y':
        shutil.rmtree(path)
        print(f"✅ Deleted {path.name}")
    else:
        print("Cancelled")

# ============================================================================
# Interactive Menu
# ============================================================================

def interactive_menu():
    """Interactive checkpoint management"""
    
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║  VibeThinker Checkpoint Manager                                    ║
    ║  Emergency rollback and checkpoint management                      ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    while True:
        checkpoints = find_checkpoints()
        best_checkpoint = analyze_checkpoints(checkpoints)
        
        print("\nOptions:")
        print("  1. Rollback to best checkpoint")
        print("  2. Rollback to specific checkpoint")
        print("  3. Delete old checkpoints")
        print("  4. Backup final model")
        print("  5. Refresh analysis")
        print("  q. Quit")
        
        choice = input("\nChoice: ").strip().lower()
        
        if choice == 'q':
            break
        
        elif choice == '1':
            if best_checkpoint:
                rollback_to_checkpoint(best_checkpoint)
                break
            else:
                print("❌ No valid checkpoint found")
        
        elif choice == '2':
            if not checkpoints:
                print("❌ No checkpoints available")
                continue
            
            print("\nAvailable checkpoints:")
            for i, ckpt in enumerate(checkpoints, 1):
                print(f"  {i}. {ckpt['path'].name} (step {ckpt['step']})")
            
            try:
                idx = int(input("Select checkpoint number: ")) - 1
                if 0 <= idx < len(checkpoints):
                    rollback_to_checkpoint(checkpoints[idx])
                    break
                else:
                    print("❌ Invalid selection")
            except ValueError:
                print("❌ Invalid input")
        
        elif choice == '3':
            if not checkpoints:
                print("❌ No checkpoints to delete")
                continue
            
            # Keep only best + last 3
            if best_checkpoint and len(checkpoints) > 5:
                to_delete = [
                    ckpt for ckpt in checkpoints 
                    if ckpt != best_checkpoint and ckpt not in checkpoints[-3:]
                ]
                
                if to_delete:
                    print(f"\nWill delete {len(to_delete)} old checkpoints:")
                    for ckpt in to_delete:
                        print(f"  - {ckpt['path'].name}")
                    
                    total_size = sum(ckpt['size_mb'] for ckpt in to_delete)
                    print(f"\nTotal space to free: {total_size:.1f} MB")
                    
                    confirm = input("Confirm deletion? [y/N]: ")
                    if confirm.lower() == 'y':
                        for ckpt in to_delete:
                            shutil.rmtree(ckpt['path'])
                            print(f"✅ Deleted {ckpt['path'].name}")
                        print(f"\n✅ Freed {total_size:.1f} MB")
                else:
                    print("No old checkpoints to delete")
            else:
                print("Not enough checkpoints to cleanup (keeping last 5)")
        
        elif choice == '4':
            final_path = OUTPUT_DIR / "final"
            if final_path.exists():
                BACKUP_DIR.mkdir(parents=True, exist_ok=True)
                import pandas as pd
                backup_path = BACKUP_DIR / f"final_backup_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
                shutil.copytree(final_path, backup_path)
                print(f"✅ Backed up to: {backup_path}")
            else:
                print("❌ No final model found")
        
        elif choice == '5':
            continue  # Loop will refresh
        
        else:
            print("❌ Invalid choice")

# ============================================================================
# CLI Operations
# ============================================================================

def cli_operations():
    """Command-line checkpoint operations"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="VibeThinker checkpoint management")
    parser.add_argument("command", choices=["list", "best", "rollback", "delete", "backup"])
    parser.add_argument("--step", type=int, help="Checkpoint step number")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompts")
    
    args = parser.parse_args()
    
    checkpoints = find_checkpoints()
    
    if args.command == "list":
        analyze_checkpoints(checkpoints)
    
    elif args.command == "best":
        best = analyze_checkpoints(checkpoints)
        if best:
            print(f"\nBest checkpoint: {best['path'].name}")
    
    elif args.command == "rollback":
        if args.step:
            ckpt = next((c for c in checkpoints if c["step"] == args.step), None)
            if ckpt:
                rollback_to_checkpoint(ckpt, backup_current=not args.yes)
            else:
                print(f"❌ Checkpoint step {args.step} not found")
        else:
            best = analyze_checkpoints(checkpoints)
            if best:
                rollback_to_checkpoint(best, backup_current=not args.yes)
    
    elif args.command == "delete":
        if args.step:
            ckpt = next((c for c in checkpoints if c["step"] == args.step), None)
            if ckpt:
                if args.yes or input(f"Delete {ckpt['path'].name}? [y/N]: ").lower() == 'y':
                    delete_checkpoint(ckpt)
            else:
                print(f"❌ Checkpoint step {args.step} not found")
    
    elif args.command == "backup":
        final_path = OUTPUT_DIR / "final"
        if final_path.exists():
            BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            import pandas as pd
            backup_path = BACKUP_DIR / f"final_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
            shutil.copytree(final_path, backup_path)
            print(f"✅ Backed up to: {backup_path}")

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import sys
    
    try:
        import pandas as pd
    except ImportError:
        print("⚠️  Installing pandas for timestamp formatting...")
        os.system("pip install pandas")
        import pandas as pd
    
    if len(sys.argv) > 1:
        cli_operations()
    else:
        interactive_menu()
