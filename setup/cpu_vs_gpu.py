"""
cpu_vs_gpu.py
Mostra na pratica POR QUE treinar IA na GPU.

Uma rede neural, por dentro, e basicamente um monte de multiplicacao de matrizes.
A CPU tem poucos nucleos muito espertos (o seu 7600X tem 6).
A GPU tem milhares de nucleos simples, perfeitos pra fazer muitas contas iguais ao mesmo tempo.

Rodar:  python cpu_vs_gpu.py
"""
import time
import torch

TAMANHO = 4096   # matriz 4096 x 4096 (~16 milhoes de numeros cada)
REPETICOES = 10


def medir(device: str) -> float:
    a = torch.rand(TAMANHO, TAMANHO, device=device)
    b = torch.rand(TAMANHO, TAMANHO, device=device)
    _ = a @ b                      # "aquecimento": a 1a execucao e sempre mais lenta
    if device == "cuda":
        torch.cuda.synchronize()   # a GPU trabalha em paralelo; esperamos ela terminar
    inicio = time.perf_counter()
    for _ in range(REPETICOES):
        _ = a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - inicio) / REPETICOES


t_cpu = medir("cpu")
print(f"CPU: {t_cpu * 1000:8.1f} ms por multiplicacao")

if torch.cuda.is_available():
    t_gpu = medir("cuda")
    print(f"GPU: {t_gpu * 1000:8.1f} ms por multiplicacao")
    print(f"\nA GPU foi {t_cpu / t_gpu:.0f}x mais rapida.")
else:
    print("GPU nao encontrada, rodei so na CPU.")
