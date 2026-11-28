"""
cap02_classificacao_airline/avaliar.py
Parte 3 do T2 em PyTorch: a prova final no conjunto de TESTE.

Rodar (da raiz, depois do treinar):   python -m cap02_classificacao_airline.avaliar

O que faz:
  1. Avalia no teste com o limiar padrao (50%): acuracia, precisao, recall, F1, AUC, matriz
  2. Escolhe um limiar melhor OLHANDO A VALIDACAO, e so depois aplica no teste
  3. Preve 3 passageiros novos (os mesmos do T2)

Gera em resultados/: cap02_matriz_confusao.png, cap02_limiar.png, cap02_metricas.json
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem precisar de janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

from comum.treino import escolher_device
from cap02_classificacao_airline.dados import criar_loaders, preparar_novos
from cap02_classificacao_airline.modelo import criar_modelo

NOMES = ["Neutro/Insatisfeito", "Satisfeito"]


def prever_probs(modelo, loader, device):
    """Passa um conjunto inteiro pela rede e devolve (probabilidades, rotulos verdadeiros)."""
    modelo.eval()
    probs, rotulos = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = modelo(x.to(device))
            probs.append(torch.sigmoid(logits).cpu())   # logit -> probabilidade de "satisfeito"
            rotulos.append(y)
    return torch.cat(probs).numpy().ravel(), torch.cat(rotulos).numpy().ravel()


def metricas(y, prob, limiar):
    """Todas as metricas para um limiar: acima dele, a rede diz 'satisfeito'."""
    pred = (prob >= limiar).astype(int)
    return {"limiar": round(float(limiar), 2),
            "acuracia": accuracy_score(y, pred),
            "precisao": precision_score(y, pred),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred)}


def mostrar(m, titulo):
    print(f"{titulo:32s} limiar {m['limiar']:.2f} | acc {m['acuracia']:.2%} | "
          f"precisao {m['precisao']:.2%} | recall {m['recall']:.2%} | F1 {m['f1']:.4f}")


def main():
    device = escolher_device()

    # Mesma semente e mesma divisao do treino: o teste e exatamente o mesmo conjunto,
    # que o treino nunca viu
    loaders, colunas, _ = criar_loaders()
    prep = joblib.load("resultados/cap02_preprocess.joblib")
    assert colunas == prep["colunas"], "As colunas mudaram desde o treino!"

    modelo = criar_modelo(len(colunas)).to(device)
    modelo.load_state_dict(torch.load("resultados/cap02_airline.pt", map_location=device))

    prob_val, y_val = prever_probs(modelo, loaders["val"], device)
    prob_te, y_te = prever_probs(modelo, loaders["teste"], device)

    # -----------------------------------------------------------------
    # 1. A prova final, com o limiar padrao de 50%
    # -----------------------------------------------------------------
    print("=" * 30, "1. PROVA FINAL NO TESTE (limiar 50%)", "=" * 30)
    m50 = metricas(y_te, prob_te, 0.5)
    auc = roc_auc_score(y_te, prob_te)
    mostrar(m50, "Teste")
    print(f"AUC: {auc:.4f}  (nao depende do limiar)\n")
    print(classification_report(y_te, (prob_te >= 0.5).astype(int), target_names=NOMES, digits=3))

    cm = confusion_matrix(y_te, (prob_te >= 0.5).astype(int))
    print("Matriz de confusao (linhas = verdade, colunas = previsao):")
    print(pd.DataFrame(cm, index=NOMES, columns=NOMES), "\n")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=NOMES).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Matriz de confusao no teste (limiar 50%)")
    fig.tight_layout(); fig.savefig("resultados/cap02_matriz_confusao.png", dpi=120); plt.close(fig)

    # -----------------------------------------------------------------
    # 2. Ajuste de limiar: escolhido na VALIDACAO, conferido no TESTE
    # -----------------------------------------------------------------
    print("=" * 30, "2. AJUSTE DE LIMIAR (escolhido na validacao)", "=" * 30)
    limiares = np.round(np.arange(0.05, 0.96, 0.01), 2)
    tabela_val = [metricas(y_val, prob_val, t) for t in limiares]
    melhor = max(tabela_val, key=lambda m: m["f1"])

    print("Na validacao, alguns limiares:")
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        mostrar(next(m for m in tabela_val if m["limiar"] == t), "  validacao")
    print(f"\nLimiar com maior F1 na validacao: {melhor['limiar']:.2f}\n")

    m_melhor = metricas(y_te, prob_te, melhor["limiar"])
    mostrar(m50, "Teste com limiar 0.50")
    mostrar(m_melhor, f"Teste com limiar {melhor['limiar']:.2f}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for chave, nome in [("precisao", "Precisao"), ("recall", "Recall"), ("f1", "F1")]:
        ax.plot(limiares, [m[chave] for m in tabela_val], label=nome)
    ax.axvline(0.5, ls=":", c="gray", label="limiar padrao (0.50)")
    ax.axvline(melhor["limiar"], ls="--", c="black", label=f"melhor F1 ({melhor['limiar']:.2f})")
    ax.set_xlabel("Limiar (acima dele = satisfeito)"); ax.set_ylabel("Valor na validacao")
    ax.set_title("Precisao x recall conforme o limiar"); ax.set_ylim(0.5, 1.01)
    ax.grid(alpha=0.3); ax.legend(loc="lower center")
    fig.tight_layout(); fig.savefig("resultados/cap02_limiar.png", dpi=120); plt.close(fig)

    # -----------------------------------------------------------------
    # 3. Passageiros novos (os mesmos 3 do T2)
    # -----------------------------------------------------------------
    print("\n" + "=" * 30, "3. PASSAGEIROS NOVOS", "=" * 30)
    notas = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
             "Gate location", "Food and drink", "Online boarding", "Seat comfort",
             "Inflight entertainment", "On-board service", "Leg room service",
             "Baggage handling", "Checkin service", "Inflight service", "Cleanliness"]
    ruins, bons = {n: 2 for n in notas}, {n: 5 for n in notas}
    novos = pd.DataFrame([
        {"Gender": "Female", "Customer Type": "Loyal Customer", "Age": 40, "Type of Travel": "Business travel",
         "Class": "Business", "Flight Distance": 2500, **bons,
         "Departure Delay in Minutes": 0, "Arrival Delay in Minutes": 0},
        {"Gender": "Male", "Customer Type": "disloyal Customer", "Age": 23, "Type of Travel": "Personal Travel",
         "Class": "Eco", "Flight Distance": 400, **ruins,
         "Departure Delay in Minutes": 90, "Arrival Delay in Minutes": 100},
        {"Gender": "Female", "Customer Type": "Loyal Customer", "Age": 55, "Type of Travel": "Business travel",
         "Class": "Eco Plus", "Flight Distance": 1200, **bons, "Inflight wifi service": 1,
         "Online boarding": 2, "Departure Delay in Minutes": 15, "Arrival Delay in Minutes": None},
    ])
    X_novos = torch.tensor(preparar_novos(novos, prep["colunas"], prep["scaler"]), dtype=torch.float32)
    modelo.eval()
    with torch.no_grad():
        prob_novos = torch.sigmoid(modelo(X_novos.to(device))).cpu().numpy().ravel()
    saida = novos[["Customer Type", "Type of Travel", "Class", "Inflight wifi service", "Online boarding"]].copy()
    saida["prob_satisfeito"] = prob_novos.round(3)
    saida["previsao"] = np.where(prob_novos >= 0.5, "satisfeito", "neutro/insatisfeito")
    print(saida.to_string())

    with open("resultados/cap02_metricas.json", "w") as f:
        json.dump({"teste_limiar_050": m50, "teste_auc": auc,
                   "limiar_escolhido_na_validacao": melhor["limiar"],
                   "teste_limiar_escolhido": m_melhor}, f, indent=1)
    print("\nSalvo em resultados/: cap02_matriz_confusao.png, cap02_limiar.png, cap02_metricas.json")


if __name__ == "__main__":
    main()
