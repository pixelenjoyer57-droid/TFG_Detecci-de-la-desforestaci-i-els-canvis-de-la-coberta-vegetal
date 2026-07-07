import torch

print("¿PyTorch detecta CUDA?:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Nombre de la GPU:", torch.cuda.get_device_name(0))
else:
    print("Sigue sin detectar la GPU. Revisa los drivers de NVIDIA.")