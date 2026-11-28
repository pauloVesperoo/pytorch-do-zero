"""
cap02_classificacao_airline/modelo.py
A mesma arquitetura do T2 em Keras: 3 camadas ocultas (128 > 64 > 32) com ReLU e dropout de 30%.

A UNICA diferenca de proposito: a saida NAO tem sigmoid.
No Keras:    Dense(1, activation="sigmoid") + loss="binary_crossentropy"
No PyTorch:  Linear(32, 1) (sem sigmoid)    + nn.BCEWithLogitsLoss()
A BCEWithLogitsLoss aplica a sigmoid por dentro, numa conta so, que e mais estavel
numericamente (evita log(0) quando a rede fica muito confiante).
"""
from torch import nn


def criar_modelo(n_features):
    return nn.Sequential(
        nn.Linear(n_features, 128),   # Dense(128): cada um dos 128 neuronios olha as 27 features
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),             # 1 numero por passageiro: o "logit" (antes da sigmoid)
    )
