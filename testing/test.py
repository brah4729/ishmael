import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"GPU Name: {torch.cuda.get_device_name(0)}")
print(f"Total VRAM: {torch.cuda.get_memory_info(0).total / 1024**3:.2f} GB")