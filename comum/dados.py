"""
comum/dados.py
Dataset generico para qualquer tabela (X numerico, y numerico), reaproveitado entre capitulos.
"""
import torch
from torch.utils.data import Dataset


class DatasetTabular(Dataset):
    """Igual ao AirlineDataset, mas sem nada especifico da Airline: serve pra qualquer tabela."""

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        # reshape(-1, 1): o alvo vira (N, 1), o mesmo formato da saida da rede (1 neuronio)
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]
