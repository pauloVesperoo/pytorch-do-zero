"""
cap02_regressao_saude/avaliar.py
A prova final da regressao, no conjunto de TESTE, com o erro em dolares.

Rodar (da raiz, depois do treinar):   python -m cap02_regressao_saude.avaliar

Compara a rede com duas referencias:
  - "chutar a media":   prever o custo medio do treino pra todo mundo (o minimo aceitavel)
  - regressao linear:   o modelo classico mais simples. A rede so se justifica se ganhar dele.

Gera em resultados/: cap02_saude_real_x_previsto.png, cap02_saude_metricas.json
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from comum.treino import escolher_device
from cap02_regressao_saude.dados import criar_loaders, preparar_novos
from cap02_regressao_saude.modelo import criar_modelo


def tensores(loader):
    """Junta todos os lotes de um loader de volta numa matriz (pra usar no sklearn)."""
    return loader.dataset.X.numpy(), loader.dataset.y.numpy()


def metricas(real, previsto):
    """Tudo em DOLARES, ja com a padronizacao desfeita."""
    return {"MAE": mean_absolute_error(real, previsto),
            "RMSE": float(np.sqrt(mean_squared_error(real, previsto))),
            "R2": r2_score(real, previsto)}


def main():
    device = escolher_device()
    loaders, colunas, _, _ = criar_loaders()
    prep = joblib.load("resultados/cap02_saude_preprocess.joblib")
    scaler_y = prep["scaler_y"]

    modelo = criar_modelo(len(colunas)).to(device)
    modelo.load_state_dict(torch.load("resultados/cap02_saude.pt", map_location=device))
    modelo.eval()

    X_tr, y_tr = tensores(loaders["treino"])
    X_te, y_te = tensores(loaders["teste"])
    # inverse_transform: da escala padronizada (perto de 0) de volta para dolares
    real = scaler_y.inverse_transform(y_te).ravel()

    with torch.no_grad():
        prev_rede = modelo(torch.tensor(X_te).to(device)).cpu().numpy()
    prev_rede = scaler_y.inverse_transform(prev_rede).ravel()

    media_treino = scaler_y.inverse_transform(y_tr).mean()
    prev_media = np.full_like(real, media_treino)

    linear = LinearRegression().fit(X_tr, y_tr)
    prev_linear = scaler_y.inverse_transform(linear.predict(X_te)).ravel()

    print("=" * 25, "PROVA FINAL NO TESTE (201 pessoas)", "=" * 25)
    print(f"Custo medio real no teste: US$ {real.mean():,.2f}\n")
    resultados = {}
    for nome, prev in [("Chutar a media", prev_media),
                       ("Regressao linear", prev_linear),
                       ("Rede neural", prev_rede)]:
        m = metricas(real, prev)
        resultados[nome] = m
        print(f"{nome:17s} | MAE US$ {m['MAE']:8,.2f} | RMSE US$ {m['RMSE']:8,.2f} | R2 {m['R2']:.3f}")

    m = resultados["Rede neural"]
    print(f"\nRede neural: erra em media {m['MAE'] / real.mean():.1%} do custo medio (MAE / media)")
    print("Referencia do T2 em Keras: MAE US$ 2.870,70 | RMSE US$ 4.557,81")

    # Real x previsto, colorido por fumante: e la que estao os maiores erros
    fumante = X_te[:, colunas.index("smoker_yes")] > 0
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(real[~fumante], prev_rede[~fumante], alpha=0.6, label="nao fumante")
    ax.scatter(real[fumante], prev_rede[fumante], alpha=0.6, label="fumante")
    lim = [0, max(real.max(), prev_rede.max()) * 1.05]
    ax.plot(lim, lim, "k--", label="previsao perfeita")
    ax.set_xlabel("Custo real (US$)"); ax.set_ylabel("Custo previsto pela rede (US$)")
    ax.set_title("Real x previsto no teste"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("resultados/cap02_saude_real_x_previsto.png", dpi=120); plt.close(fig)

    erro = np.abs(real - prev_rede)
    print(f"\nErro medio da rede: nao fumantes US$ {erro[~fumante].mean():,.0f} | "
          f"fumantes US$ {erro[fumante].mean():,.0f}")

    print("\n" + "=" * 25, "PESSOAS NOVAS (as mesmas do T2)", "=" * 25)
    novos = pd.DataFrame([
        {"age": 25, "sex": "male",   "bmi": 22.0, "children": 0, "smoker": "no",  "region": "southwest"},
        {"age": 45, "sex": "female", "bmi": 31.5, "children": 2, "smoker": "no",  "region": "northeast"},
        {"age": 50, "sex": "male",   "bmi": 34.0, "children": 1, "smoker": "yes", "region": "southeast"},
    ])
    X_novos = torch.tensor(preparar_novos(novos, prep["colunas"], prep["scaler_X"]), dtype=torch.float32)
    with torch.no_grad():
        p = modelo(X_novos.to(device)).cpu().numpy()
    novos["custo_previsto_US$"] = scaler_y.inverse_transform(p).ravel().round(2)
    print(novos.to_string())

    with open("resultados/cap02_saude_metricas.json", "w") as f:
        json.dump(resultados, f, indent=1)
    print("\nSalvo em resultados/: cap02_saude_real_x_previsto.png, cap02_saude_metricas.json")


if __name__ == "__main__":
    main()
