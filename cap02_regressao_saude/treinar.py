"""
cap02_regressao_saude/treinar.py
Treina a rede que preve o custo do plano de saude.

Rodar (da raiz):   python -m cap02_regressao_saude.treinar

O motor de treino (comum/treino.py) e EXATAMENTE o mesmo da classificacao.
So mudam: a loss (MSELoss) e a ausencia de acertos_fn (em regressao nao existe "acertou").
"""
import json
import os

import joblib
import torch
from torch import nn

from comum.treino import escolher_device, fixar_semente, treinar
from cap02_regressao_saude.dados import criar_loaders
from cap02_regressao_saude.modelo import criar_modelo


def main():
    fixar_semente(42)
    device = escolher_device()

    loaders, colunas, scaler_X, scaler_y = criar_loaders(batch_size=32)
    modelo = criar_modelo(len(colunas)).to(device)
    print(f"Parametros treinaveis: {sum(p.numel() for p in modelo.parameters()):,}\n")

    # MSE: media dos erros AO QUADRADO. Errar um fumante em US$ 20.000 pesa 100x mais
    # que errar alguem em US$ 2.000, e e isso que a gente quer.
    loss_fn = nn.MSELoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        otimizador, mode="min", factor=0.5, patience=7, min_lr=1e-5)

    # Paciencia maior que na Airline (20, igual ao T2): com so 201 pessoas na validacao,
    # a loss oscila bastante de uma epoca pra outra, e 5 epocas parariam cedo demais
    historico = treinar(modelo, loaders, loss_fn, otimizador, device,
                        epocas=300, paciencia=20, scheduler=scheduler)   # sem acertos_fn

    os.makedirs("resultados", exist_ok=True)
    torch.save(modelo.state_dict(), "resultados/cap02_saude.pt")
    joblib.dump({"colunas": colunas, "scaler_X": scaler_X, "scaler_y": scaler_y},
                "resultados/cap02_saude_preprocess.joblib")
    with open("resultados/cap02_saude_historico.json", "w") as f:
        json.dump(historico, f, indent=1)

    melhor = min(historico, key=lambda r: r["loss_val"])
    print(f"\nMelhor epoca: {melhor['epoca']} | MSE val {melhor['loss_val']:.4f} (escala padronizada)")
    print("Salvo em resultados/: cap02_saude.pt, cap02_saude_preprocess.joblib, cap02_saude_historico.json")


if __name__ == "__main__":
    main()
