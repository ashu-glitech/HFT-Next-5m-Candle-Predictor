import torch
import sys

def check_gpu():
    print("--- GPU HARDWARE CHECK ---")
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"Compute Capability: {torch.cuda.get_device_capability(0)}")
        print(f"VRAM Total: {torch.cuda.get_device_properties(0).total_memory / 1024**2:.2f} MB")
    else:
        print("❌ NO CUDA GPU DETECTED. Make sure NVIDIA drivers and CUDA toolkit are installed.")

if __name__ == "__main__":
    try:
        check_gpu()
    except Exception as e:
        print(f"❌ ERROR: {e}")
