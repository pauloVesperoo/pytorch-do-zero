"""
cap01_cnn_cifar10/treinar.py
A CNN no CIFAR-10 do T2, agora em PyTorch e com o loop de treino escrito "na mao".

Rodar (da raiz do projeto):  python -m cap01_cnn_cifar10.treinar
Teste rapido:                python -m cap01_cnn_cifar10.treinar --teste   (dados falsos, so pra ver se o codigo roda)

O que voce vai ver: a cada epoca, o erro (loss) caindo e a acuracia subindo,
e quanto tempo cada epoca levou na GPU.
"""
import argparse
import json
import os
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

parser = argparse.ArgumentParser()
parser.add_argument("--epocas", type=int, default=10)
parser.add_argument("--teste", action="store_true", help="usa dados falsos, sem baixar o CIFAR-10")
args = parser.parse_args()

# ---------------------------------------------------------------------
# 1. Onde rodar: GPU se tiver, senao CPU
# ---------------------------------------------------------------------
# No Keras isso e automatico. No PyTorch voce decide e manda cada coisa pro lugar certo.
os.makedirs("resultados", exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Treinando em:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")

# ---------------------------------------------------------------------
# 2. Dados
# ---------------------------------------------------------------------
# Mesma ideia do T2: transformar pixel (0 a 255) em numero pequeno e centrado.
# Normalize usa a media e o desvio padrao de cada canal (R, G, B) do CIFAR-10.
media, desvio = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

transform_treino = transforms.Compose([
    transforms.RandomHorizontalFlip(),      # data augmentation: espelha a imagem as vezes
    transforms.RandomCrop(32, padding=4),   # e desloca um pouquinho. Ajuda contra overfitting.
    transforms.ToTensor(),
    transforms.Normalize(media, desvio),
])
transform_teste = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(media, desvio),
])

if args.teste:
    treino = datasets.FakeData(2000, (3, 32, 32), 10, transform=transform_teste)
    teste = datasets.FakeData(500, (3, 32, 32), 10, transform=transform_teste)
else:
    treino = datasets.CIFAR10("dados", train=True, download=True, transform=transform_treino)
    teste = datasets.CIFAR10("dados", train=False, download=True, transform=transform_teste)

# DataLoader = quem entrega os dados em lotes (o batch_size do Keras)
loader_treino = DataLoader(treino, batch_size=128, shuffle=True, num_workers=2)
loader_teste = DataLoader(teste, batch_size=256, num_workers=2)

CLASSES = ["aviao", "carro", "passaro", "gato", "cervo",
           "cachorro", "sapo", "cavalo", "navio", "caminhao"]

# ---------------------------------------------------------------------
# 3. A rede (equivalente ao keras.Sequential do T2)
# ---------------------------------------------------------------------
# Diferenca pro Keras: aqui voce informa quantos canais ENTRAM e quantos SAEM em cada camada.
def bloco(entrada, saida):
    return nn.Sequential(
        nn.Conv2d(entrada, saida, kernel_size=3, padding=1),
        nn.BatchNorm2d(saida),
        nn.ReLU(),
        nn.Conv2d(saida, saida, kernel_size=3, padding=1),
        nn.BatchNorm2d(saida),
        nn.ReLU(),
        nn.MaxPool2d(2),        # reduz a imagem pela metade: 32 -> 16 -> 8 -> 4
        nn.Dropout(0.25),
    )

modelo = nn.Sequential(
    bloco(3, 32),               # 3 canais de entrada (RGB)
    bloco(32, 64),
    bloco(64, 128),
    nn.Flatten(),               # 128 canais x 4 x 4 pixels = 2048 numeros
    nn.Linear(128 * 4 * 4, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 10),         # 10 classes. Sem softmax: a loss abaixo ja faz isso por dentro
).to(device)                    # manda a rede pra GPU

total_params = sum(p.numel() for p in modelo.parameters())
print(f"Parametros treinaveis: {total_params:,}")

# ---------------------------------------------------------------------
# 4. Loss e otimizador (o model.compile do Keras)
# ---------------------------------------------------------------------
loss_fn = nn.CrossEntropyLoss()     # = sparse_categorical_crossentropy com from_logits=True
otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)


# ---------------------------------------------------------------------
# 5. Avaliacao
# ---------------------------------------------------------------------
def avaliar(loader):
    modelo.eval()                   # modo avaliacao: desliga dropout, BatchNorm usa estatisticas fixas
    acertos, total = 0, 0
    with torch.no_grad():           # nao precisa calcular gradiente so pra prever
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = modelo(x).argmax(dim=1)
            acertos += (pred == y).sum().item()
            total += y.size(0)
    return acertos / total


# ---------------------------------------------------------------------
# 6. O loop de treino: o que o model.fit() faz escondido
# ---------------------------------------------------------------------
historico = []   # guarda os numeros de cada epoca, pra desenhar as curvas depois

for epoca in range(1, args.epocas + 1):
    modelo.train()                  # modo treino: liga dropout
    inicio = time.perf_counter()
    soma_loss, acertos, total = 0.0, 0, 0

    for x, y in loader_treino:
        x, y = x.to(device), y.to(device)   # manda o lote pra GPU

        saida = modelo(x)                   # 1. forward: a rede faz a previsao
        loss = loss_fn(saida, y)            # 2. mede o quanto errou

        otimizador.zero_grad()              # 3. zera os gradientes do lote anterior
        loss.backward()                     # 4. backpropagation: calcula o gradiente de cada peso
        otimizador.step()                   # 5. ajusta os pesos na direcao que diminui o erro

        soma_loss += loss.item() * y.size(0)
        acertos += (saida.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    if device == "cuda":
        torch.cuda.synchronize()
    tempo = time.perf_counter() - inicio
    acc_teste = avaliar(loader_teste)
    print(f"Epoca {epoca:2d} | loss {soma_loss / total:.3f} | "
          f"acc treino {acertos / total:.1%} | acc teste {acc_teste:.1%} | {tempo:.1f}s")
    historico.append({"epoca": epoca, "loss": soma_loss / total,
                      "acc_treino": acertos / total, "acc_teste": acc_teste})
    with open("resultados/cap01_historico.json", "w") as f:   # salva a cada epoca: da pra ver mesmo se parar no meio
        json.dump(historico, f)

# ---------------------------------------------------------------------
# 7. Salvar e testar numa imagem "nova"
# ---------------------------------------------------------------------
torch.save(modelo.state_dict(), "resultados/cap01_cnn_cifar10.pt")
print("\nModelo salvo em resultados/cap01_cnn_cifar10.pt")

modelo.eval()
x, y = teste[0]
with torch.no_grad():
    probs = torch.softmax(modelo(x.unsqueeze(0).to(device)), dim=1)[0]
print(f"Imagem de teste: era '{CLASSES[y]}', a rede disse '{CLASSES[probs.argmax()]}' "
      f"com {probs.max():.0%} de confianca")
