"""
testar_gpu.py
Confere se o PyTorch esta enxergando a sua GPU AMD.

Rodar:  python testar_gpu.py
"""
import torch

print("Versao do PyTorch:", torch.__version__)
# Em placa AMD, torch.version.hip mostra a versao do ROCm/HIP.
# Em placa NVIDIA, isso seria None e torch.version.cuda teria a versao do CUDA.
print("Versao HIP (ROCm):", getattr(torch.version, "hip", None))

# Detalhe importante: mesmo em AMD, o PyTorch usa o nome "cuda" para a GPU.
# O ROCm se "disfarca" de CUDA pra que o mesmo codigo rode nas duas marcas.
if not torch.cuda.is_available():
    print("\nGPU NAO encontrada. O PyTorch vai rodar so na CPU.")
    print("Veja a secao 'Deu problema?' do GUIA.md.")
    raise SystemExit(1)

props = torch.cuda.get_device_properties(0)
print("GPU:", torch.cuda.get_device_name(0))
print(f"Memoria da GPU (VRAM): {props.total_memory / 1024**3:.1f} GB")

# Teste rapido: multiplicar duas matrizes na GPU
a = torch.rand(2000, 2000, device="cuda")
b = torch.rand(2000, 2000, device="cuda")
c = a @ b
torch.cuda.synchronize()
print("\nMultiplicacao de matrizes na GPU: OK, resultado com formato", tuple(c.shape))
print("Tudo certo, sua GPU esta pronta pra treinar modelos!")
