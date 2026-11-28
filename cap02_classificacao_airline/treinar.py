"""
cap02_classificacao_airline/treinar.py
Parte 2 do T2 em PyTorch: treina a rede de satisfacao de passageiros.

Rodar (da raiz do projeto):   python -m cap02_classificacao_airline.treinar

Gera em resultados/:
  cap02_airline.pt          pesos da melhor epoca
  cap02_preprocess.joblib   colunas e scaler (pra prever passageiros novos na parte 3)
  cap02_historico.json      loss e acuracia por epoca (pra desenhar as curvas)

Repare: o conjunto de TESTE nao e usado aqui. Ele fica guardado pra parte 3,
onde sera olhado uma unica vez, como uma prova final.
"""
import json
import os

import joblib
import torch
from torch import nn

from comum.treino import escolher_device, fixar_semente, treinar
from cap02_classificacao_airline.dados import criar_loaders
from cap02_classificacao_airline.modelo import criar_modelo


def acertos_binarios(saida, y):
    """
    A saida e um logit (qualquer numero real). sigmoid(logit) >= 0.5 equivale a logit >= 0,
    entao nem precisa calcular a sigmoid pra decidir a classe.
    """
    previsto = (saida >= 0).float()
    return (previsto == y).sum().item()


def main():
    fixar_semente(42)
    device = escolher_device()
    print("Treinando em:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")

    loaders, colunas, scaler = criar_loaders(batch_size=256)
    modelo = criar_modelo(n_features=len(colunas)).to(device)
    print(f"Parametros treinaveis: {sum(p.numel() for p in modelo.parameters()):,}\n")

    loss_fn = nn.BCEWithLogitsLoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)

    # ReduceLROnPlateau: se a loss de validacao passar 2 epocas sem melhorar,
    # corta a learning rate pela metade (passos menores pra "assentar" no fundo do vale)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        otimizador, mode="min", factor=0.5, patience=2, min_lr=1e-5)

    historico = treinar(modelo, loaders, loss_fn, otimizador, device,
                        epocas=50, paciencia=5, scheduler=scheduler,
                        acertos_fn=acertos_binarios)

    os.makedirs("resultados", exist_ok=True)
    torch.save(modelo.state_dict(), "resultados/cap02_airline.pt")
    joblib.dump({"colunas": colunas, "scaler": scaler}, "resultados/cap02_preprocess.joblib")
    with open("resultados/cap02_historico.json", "w") as f:
        json.dump(historico, f, indent=1)

    melhor = min(historico, key=lambda r: r["loss_val"])
    print(f"\nMelhor epoca: {melhor['epoca']} | acc val {melhor['acc_val']:.2%} | loss val {melhor['loss_val']:.4f}")
    print("Salvo em resultados/: cap02_airline.pt, cap02_preprocess.joblib, cap02_historico.json")


if __name__ == "__main__":
    main()
