"""
cap02_regressao_saude/dados.py
Parte 4 do T2 em PyTorch: dados do Medical Cost (custo anual de plano de saude, em US$).

O pre-processamento e o mesmo do T2 (secao 2.2 do notebook):
  1. one-hot em sex, smoker e region, com drop_first=True
  2. divisao 70/15/15 (sem estratificar: o alvo e um numero, nao uma classe)
  3. StandardScaler nas features, fit so no treino
  4. StandardScaler TAMBEM no alvo (charges), fit so no treino

Rodar sozinho pra testar (da raiz):   python -m cap02_regressao_saude.dados
"""
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from comum.dados import DatasetTabular

SEED = 42
ALVO = "charges"
COLS_CATEGORICAS = ["sex", "smoker", "region"]


def carregar_saude(pasta="dados"):
    caminho = os.path.join(pasta, "insurance.csv")
    if not os.path.exists(caminho):
        import kagglehub
        caminho = os.path.join(kagglehub.dataset_download("mirichoi0218/insurance"), "insurance.csv")
    return pd.read_csv(caminho)


def preparar(df):
    """drop_first=True: pra 'smoker', uma coluna smoker_yes (0/1) ja diz tudo; a smoker_no seria redundante."""
    X = pd.get_dummies(df.drop(columns=ALVO), columns=COLS_CATEGORICAS, drop_first=True, dtype=float)
    y = df[ALVO].values.reshape(-1, 1)
    return X, y


def preparar_novos(df_novo, colunas, scaler_X):
    """Pessoas novas, com as colunas e o scaler SALVOS do treino."""
    X = pd.get_dummies(df_novo, columns=COLS_CATEGORICAS, dtype=float)
    X = X.reindex(columns=colunas, fill_value=0.0)
    return scaler_X.transform(X.values)


def dividir_e_padronizar(X, y):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=SEED)

    scaler_X = StandardScaler()
    X_tr, X_val, X_te = scaler_X.fit_transform(X_tr), scaler_X.transform(X_val), scaler_X.transform(X_te)

    # O alvo vai de ~US$ 1.000 a ~US$ 63.000. Se a rede tentasse acertar esses valores direto,
    # os erros (e os gradientes) no comeco seriam gigantes e o treino ficaria instavel.
    # Padronizando, a rede preve numeros perto de 0; depois a gente desfaz (inverse_transform)
    # pra voltar a dolares.
    scaler_y = StandardScaler()
    y_tr, y_val, y_te = scaler_y.fit_transform(y_tr), scaler_y.transform(y_val), scaler_y.transform(y_te)
    return (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler_X, scaler_y


def criar_loaders(batch_size=32):
    X, y = preparar(carregar_saude())
    colunas = list(X.columns)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler_X, scaler_y = dividir_e_padronizar(X.values, y)
    loaders = {
        "treino": DataLoader(DatasetTabular(X_tr, y_tr), batch_size=batch_size, shuffle=True),
        "val": DataLoader(DatasetTabular(X_val, y_val), batch_size=256),
        "teste": DataLoader(DatasetTabular(X_te, y_te), batch_size=256),
    }
    return loaders, colunas, scaler_X, scaler_y


if __name__ == "__main__":
    loaders, colunas, scaler_X, scaler_y = criar_loaders()
    print("Features:", colunas)
    for nome, loader in loaders.items():
        print(f"{nome:7s}: {len(loader.dataset):5d} pessoas | {len(loader):3d} lotes")
    print(f"\nCusto medio no treino: US$ {scaler_y.mean_[0]:,.2f} (desvio US$ {scaler_y.scale_[0]:,.2f})")
    print("Depois de padronizar, a rede ve esse custo medio como 0 e um desvio como 1.")
