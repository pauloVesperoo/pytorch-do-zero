"""
cap02_regressao_saude/modelo.py
A mesma rede do T2: 2 camadas ocultas (64 > 32), sem dropout, saida linear.

Por que menor que a da Airline: aqui sao so 8 features e ~940 pessoas de treino.
Uma rede grande teria muito mais pesos do que exemplos e decoraria o treino.

Por que a saida e LINEAR (sem ativacao): em regressao a rede preve um numero qualquer.
Uma sigmoid prenderia a saida entre 0 e 1; uma ReLU cortaria os negativos
(e o alvo padronizado TEM negativos: todo custo abaixo da media vira negativo).
"""
from torch import nn


def criar_modelo(n_features):
    return nn.Sequential(
        nn.Linear(n_features, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),   # 1 numero: o custo previsto (na escala padronizada)
    )
