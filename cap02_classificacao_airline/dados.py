"""
cap02_classificacao_airline/dados.py
Parte 1 do T2 em PyTorch: tudo o que transforma o CSV da Airline em lotes prontos pra rede.

O pre-processamento e EXATAMENTE o do T2 em Keras (secao 1.2 do notebook):
  1. remove 'Unnamed: 0' e 'id'
  2. preenche os nulos do atraso na chegada com o atraso na partida
  3. log1p nos atrasos
  4. one-hot nas 4 categoricas
  5. divisao 70/15/15 estratificada
  6. StandardScaler com fit SO no treino

O que e novo em relacao ao Keras: as classes Dataset e DataLoader do PyTorch.

Rodar sozinho pra testar (da raiz do projeto):   python -m cap02_classificacao_airline.dados
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

SEED = 42
ALVO = "satisfaction"
COLS_ATRASO = ["Departure Delay in Minutes", "Arrival Delay in Minutes"]
COLS_CATEGORICAS = ["Gender", "Customer Type", "Type of Travel", "Class"]


# ---------------------------------------------------------------------
# 1. Carregar o CSV
# ---------------------------------------------------------------------
def carregar_airline(pasta="dados"):
    """Usa os CSVs da pasta se existirem; senao baixa do Kaggle com o kagglehub."""
    arquivos = ["train.csv", "test.csv"]
    if not all(os.path.exists(os.path.join(pasta, a)) for a in arquivos):
        import kagglehub
        pasta = kagglehub.dataset_download("teejmahal20/airline-passenger-satisfaction")
    # O Kaggle ja separa em train/test, mas a gente junta e faz a NOSSA divisao 70/15/15
    return pd.concat([pd.read_csv(os.path.join(pasta, a)) for a in arquivos], ignore_index=True)


# ---------------------------------------------------------------------
# 2. Pre-processar (igual ao T2)
# ---------------------------------------------------------------------
def preparar(df):
    """Recebe o DataFrame cru e devolve X (features) e y (alvo 0/1)."""
    df = df.drop(columns=["Unnamed: 0", "id"]).copy()
    df["Arrival Delay in Minutes"] = df["Arrival Delay in Minutes"].fillna(df["Departure Delay in Minutes"])
    df[COLS_ATRASO] = np.log1p(df[COLS_ATRASO])

    y = (df[ALVO] == "satisfied").astype(np.float32).values
    X = pd.get_dummies(df.drop(columns=ALVO), columns=COLS_CATEGORICAS, dtype=float)
    return X, y


def preparar_novos(df_novo, colunas, scaler):
    """
    Prepara passageiros NOVOS (sem a coluna satisfaction) exatamente como no treino.
    Usa as colunas e o scaler SALVOS do treino, nunca recalculados: se o scaler fosse
    refeito com 3 passageiros, a media e o desvio seriam outros e a rede receberia lixo.
    """
    df = df_novo.copy()
    df["Arrival Delay in Minutes"] = df["Arrival Delay in Minutes"].fillna(df["Departure Delay in Minutes"])
    df[COLS_ATRASO] = np.log1p(df[COLS_ATRASO])
    X = pd.get_dummies(df, columns=COLS_CATEGORICAS, dtype=float)
    # reindex: garante as mesmas 27 colunas, na mesma ordem. Se um passageiro novo
    # nao tem, por exemplo, "Class_Eco Plus", a coluna e criada com 0
    X = X.reindex(columns=colunas, fill_value=0.0)
    return scaler.transform(X.values)


# ---------------------------------------------------------------------
# 3. Dividir e padronizar
# ---------------------------------------------------------------------
def dividir_e_padronizar(X, y):
    """70% treino, 15% validacao, 15% teste, mantendo a proporcao de satisfeitos em cada parte."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    # fit SO no treino: a validacao e o teste fazem o papel de dados "do futuro",
    # entao a media e o desvio nao podem ter sido calculados olhando pra eles
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)
    X_te = scaler.transform(X_te)
    return (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler


# ---------------------------------------------------------------------
# 4. Dataset: a "ponte" entre os seus dados e o PyTorch
# ---------------------------------------------------------------------
class AirlineDataset(Dataset):
    """
    Um Dataset do PyTorch so precisa responder duas perguntas:
      __len__     -> quantos exemplos voce tem?
      __getitem__ -> me da o exemplo numero i
    O DataLoader usa essas duas pra montar os lotes sozinho.
    """

    def __init__(self, X, y):
        # Converte tudo pra tensor UMA vez aqui, e nao a cada exemplo (seria lento)
        self.X = torch.tensor(X, dtype=torch.float32)
        # unsqueeze(1): (N,) -> (N, 1). A rede vai ter 1 saida por passageiro,
        # e a loss exige que o alvo tenha o mesmo formato da saida
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


# ---------------------------------------------------------------------
# 5. Juntar tudo: do CSV aos DataLoaders
# ---------------------------------------------------------------------
def criar_loaders(batch_size=256):
    X, y = preparar(carregar_airline())
    colunas = list(X.columns)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler = dividir_e_padronizar(X.values, y)

    loaders = {
        # shuffle so no treino: embaralhar a validacao/teste nao muda o resultado, so gasta tempo
        "treino": DataLoader(AirlineDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True),
        "val": DataLoader(AirlineDataset(X_val, y_val), batch_size=1024),
        "teste": DataLoader(AirlineDataset(X_te, y_te), batch_size=1024),
    }
    # colunas e scaler sao guardados pra prever passageiros NOVOS depois (parte 3)
    return loaders, colunas, scaler


# ---------------------------------------------------------------------
# Teste rapido: python -m cap02_classificacao_airline.dados
# ---------------------------------------------------------------------
if __name__ == "__main__":
    loaders, colunas, scaler = criar_loaders()

    print(f"Features depois do one-hot: {len(colunas)}")
    for nome, loader in loaders.items():
        y = loader.dataset.y
        print(f"{nome:7s}: {len(loader.dataset):6d} passageiros | "
              f"{len(loader):4d} lotes | satisfeitos = {y.mean():.2%}")

    # Olhando UM lote por dentro
    X_lote, y_lote = next(iter(loaders["treino"]))
    print("\nUm lote de treino:")
    print("  X:", tuple(X_lote.shape), X_lote.dtype, "-> (passageiros no lote, features)")
    print("  y:", tuple(y_lote.shape), y_lote.dtype, "-> (passageiros no lote, 1 alvo)")
    print(f"  media das features no lote: {X_lote.mean():.3f} (perto de 0 = padronizado)")
    print(f"  alvos dos 10 primeiros: {y_lote[:10].squeeze().tolist()}")
