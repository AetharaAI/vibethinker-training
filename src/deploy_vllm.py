#!/usr/bin/env python3
"""
VibeThinker Fine-Tuned Model - vLLM Deployment
Deploy fine-tuned model on OVHcloud L40S for production inference
"""

import subprocess
import sys
from pathlib import Path

# ============================================================================
# Configuration
# ============================================================================

# Model paths
BASE_MODEL = "./models/VibeThinker-1.5B"
LORA_ADAPTER = "./vibethinker-cory-method/final"

# vLLM settings
VLLM_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "model": BASE_MODEL,
    "enable_lora": True,
    "lora_modules": f"cory-method={LORA_ADAPTER}",
    "max_loras": 1,
    "max_model_len": 4096,
    "gpu_memory_utilization": 0.90,  # Use 90% of GPU memory
    "trust_remote_code": True,
    "dtype": "bfloat16",
    
    # VibeThinker-specific generation settings
    "default_max_tokens": 4096,
    "default_temperature": 0.6,
    "default_top_p": 0.95,
    "default_top_k": -1,  # Skip top_k
}

# API settings
API_KEY = "your-api-key-here"  # Set this or use environment variable
ALLOWED_ORIGINS = ["https://aetherpro.tech", "https://api.aetherpro.tech"]

# ============================================================================
# Deployment Functions
# ============================================================================

def check_vllm_installed():
    """Check if vLLM is installed"""
    try:
        import vllm
        print(f"✅ vLLM {vllm.__version__} installed")
        return True
    except ImportError:
        print("❌ vLLM not installed")
        print("Install with: pip install vllm>=0.10.1")
        return False

def build_vllm_command() -> list:
    """Build vLLM server launch command"""
    
    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--host", VLLM_CONFIG["host"],
        "--port", str(VLLM_CONFIG["port"]),
        "--model", VLLM_CONFIG["model"],
        "--enable-lora",
        "--lora-modules", VLLM_CONFIG["lora_modules"],
        "--max-loras", str(VLLM_CONFIG["max_loras"]),
        "--max-model-len", str(VLLM_CONFIG["max_model_len"]),
        "--gpu-memory-utilization", str(VLLM_CONFIG["gpu_memory_utilization"]),
        "--trust-remote-code",
        "--dtype", VLLM_CONFIG["dtype"],
    ]
    
    # Add CORS for API access
    if ALLOWED_ORIGINS:
        cmd.extend(["--allowed-origins", ",".join(ALLOWED_ORIGINS)])
    
    # Add API key if provided
    if API_KEY and API_KEY != "your-api-key-here":
        cmd.extend(["--api-key", API_KEY])
    
    return cmd

def launch_vllm_server():
    """Launch vLLM server"""
    
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║  VibeThinker Fine-Tuned Model - vLLM Deployment                    ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Check vLLM
    if not check_vllm_installed():
        sys.exit(1)
    
    # Verify model exists
    if not Path(BASE_MODEL).exists():
        print(f"❌ Base model not found: {BASE_MODEL}")
        sys.exit(1)
    
    if not Path(LORA_ADAPTER).exists():
        print(f"❌ LoRA adapter not found: {LORA_ADAPTER}")
        sys.exit(1)
    
    print(f"✅ Base model: {BASE_MODEL}")
    print(f"✅ LoRA adapter: {LORA_ADAPTER}")
    
    # Build command
    cmd = build_vllm_command()
    
    print("\n" + "="*80)
    print("Launching vLLM server with configuration:")
    print("="*80)
    print(f"  Host: {VLLM_CONFIG['host']}")
    print(f"  Port: {VLLM_CONFIG['port']}")
    print(f"  Model: {VLLM_CONFIG['model']}")
    print(f"  LoRA: {VLLM_CONFIG['lora_modules']}")
    print(f"  Max length: {VLLM_CONFIG['max_model_len']}")
    print(f"  GPU memory: {VLLM_CONFIG['gpu_memory_utilization']*100}%")
    print(f"  Dtype: {VLLM_CONFIG['dtype']}")
    print("="*80 + "\n")
    
    print("Server will be available at:")
    print(f"  http://localhost:{VLLM_CONFIG['port']}/v1")
    print(f"  OpenAI-compatible endpoint: http://localhost:{VLLM_CONFIG['port']}/v1/chat/completions")
    print("")
    print("Test with curl:")
    print(f"""
  curl http://localhost:{VLLM_CONFIG['port']}/v1/chat/completions \\
    -H "Content-Type: application/json" \\
    -d '{{
      "model": "{VLLM_CONFIG['model']}",
      "messages": [
        {{"role": "user", "content": "Debug this: My API returns 502 errors randomly"}}
      ],
      "lora_modules": ["cory-method"],
      "temperature": 0.6,
      "max_tokens": 1024
    }}'
    """)
    
    print("\nPress Ctrl+C to stop the server\n")
    print("="*80 + "\n")
    
    # Launch server
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\n✅ Server stopped")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Server failed: {e}")
        sys.exit(1)

# ============================================================================
# Production Deployment (systemd service)
# ============================================================================

def generate_systemd_service():
    """Generate systemd service file for production deployment"""
    
    cmd = build_vllm_command()
    cmd_str = " ".join(cmd)
    
    service_content = f"""[Unit]
Description=VibeThinker Fine-Tuned Model (vLLM)
After=network.target

[Service]
Type=simple
User={os.getenv('USER', 'cory')}
WorkingDirectory={Path.cwd()}
Environment="CUDA_VISIBLE_DEVICES=0"
ExecStart={cmd_str}
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"""
    
    service_file = Path("vibethinker-vllm.service")
    service_file.write_text(service_content)
    
    print(f"""
    ╔════════════════════════════════════════════════════════════════════╗
    ║  Systemd Service Generated                                         ║
    ╚════════════════════════════════════════════════════════════════════╝
    
    Service file created: {service_file}
    
    To install as system service:
    
    1. Copy service file:
       sudo cp {service_file} /etc/systemd/system/
    
    2. Reload systemd:
       sudo systemctl daemon-reload
    
    3. Enable service:
       sudo systemctl enable vibethinker-vllm
    
    4. Start service:
       sudo systemctl start vibethinker-vllm
    
    5. Check status:
       sudo systemctl status vibethinker-vllm
    
    6. View logs:
       sudo journalctl -u vibethinker-vllm -f
    """)

# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Deploy VibeThinker fine-tuned model with vLLM")
    parser.add_argument(
        "--mode",
        choices=["dev", "prod", "systemd"],
        default="dev",
        help="Deployment mode: dev (interactive), prod (background), systemd (generate service)"
    )
    parser.add_argument("--api-key", help="API key for authentication")
    
    args = parser.parse_args()
    
    # Set API key if provided
    if args.api_key:
        global API_KEY
        API_KEY = args.api_key
    
    if args.mode == "systemd":
        generate_systemd_service()
    else:
        launch_vllm_server()

if __name__ == "__main__":
    import os
    main()
