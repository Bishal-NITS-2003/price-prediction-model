import torch
print("CUDA available:", torch.cuda.is_available())
print("Device name:", torch.cuda.get_device_name(0))
print("Torch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)