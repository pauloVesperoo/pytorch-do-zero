"""
comum/treino.py
O "motor" de treino reaproveitado por todos os capitulos.

No Keras, tudo isto estava escondido dentro de:
    model.fit(..., validation_data=..., callbacks=[EarlyStopping(...), ReduceLROnPlateau(...)])
Aqui cada peca esta escrita e explicada.
"""
import copy
import random
import time

import numpy as np
import torch


# ---------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------
def escolher_device():
    """GPU se tiver (em AMD o nome tambem e 'cuda'), senao CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def fixar_semente(seed=42):
    """
    A rede comeca com pesos aleatorios e o DataLoader sorteia a ordem dos lotes.
    Fixar a semente faz o sorteio ser sempre o mesmo: rodar duas vezes da o mesmo resultado.
    E o tf.keras.utils.set_random_seed(SEED) do T2.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------
# Early stopping escrito a mao
# ---------------------------------------------------------------------
class EarlyStopping:
    """
    Para o treino quando a loss de validacao passa `paciencia` epocas sem melhorar,
    e guarda uma copia dos pesos da MELHOR epoca (o restore_best_weights=True do Keras).

    min_delta: uma melhora menor que isso nao conta (evita continuar por ganhos de 0,0001).
    """

    def __init__(self, paciencia=5, min_delta=0.0):
        self.paciencia = paciencia
        self.min_delta = min_delta
        self.melhor_loss = float("inf")   # comeca "infinitamente ruim": a 1a epoca sempre melhora
        self.melhor_epoca = 0
        self.melhores_pesos = None
        self.epocas_sem_melhora = 0

    def verificar(self, val_loss, modelo, epoca):
        """Chamado no fim de cada epoca. Devolve True quando e hora de parar."""
        if val_loss < self.melhor_loss - self.min_delta:
            # Melhorou: anota e tira uma "foto" dos pesos.
            # deepcopy e obrigatorio: sem ele, guardariamos uma referencia aos pesos,
            # que continuam mudando nas proximas epocas.
            self.melhor_loss = val_loss
            self.melhor_epoca = epoca
            self.melhores_pesos = copy.deepcopy(modelo.state_dict())
            self.epocas_sem_melhora = 0
        else:
            self.epocas_sem_melhora += 1
        return self.epocas_sem_melhora >= self.paciencia

    def restaurar(self, modelo):
        """Volta o modelo para os pesos da melhor epoca."""
        if self.melhores_pesos is not None:
            modelo.load_state_dict(self.melhores_pesos)


# ---------------------------------------------------------------------
# Uma passada pelos dados
# ---------------------------------------------------------------------
def rodar_epoca(modelo, loader, loss_fn, device, otimizador=None, acertos_fn=None):
    """
    Se receber um otimizador, TREINA (ajusta os pesos).
    Se nao receber, so AVALIA (mede a loss, sem mexer em nada).
    Uma funcao so pros dois casos evita duplicar o mesmo loop.

    acertos_fn(saida, y) -> quantos acertos no lote (opcional; so faz sentido em classificacao)
    """
    treinando = otimizador is not None
    modelo.train() if treinando else modelo.eval()   # liga/desliga dropout e BatchNorm

    soma_loss, acertos, total = 0.0, 0, 0
    with torch.set_grad_enabled(treinando):          # gradiente so quando treina: economiza memoria
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            saida = modelo(x)                        # 1. forward
            loss = loss_fn(saida, y)                 # 2. loss
            if treinando:
                otimizador.zero_grad()               # 3. zera gradientes
                loss.backward()                      # 4. backpropagation
                otimizador.step()                    # 5. ajusta os pesos
            # loss.item() e a MEDIA do lote; multiplicar pelo tamanho do lote
            # da a soma, pra no fim dividir pelo total e ter a media exata da epoca
            soma_loss += loss.item() * len(y)
            total += len(y)
            if acertos_fn is not None:
                acertos += acertos_fn(saida, y)

    resultado = {"loss": soma_loss / total}
    if acertos_fn is not None:
        resultado["acc"] = acertos / total
    return resultado


# ---------------------------------------------------------------------
# O treino completo: o model.fit() escrito a mao
# ---------------------------------------------------------------------
def treinar(modelo, loaders, loss_fn, otimizador, device, epocas=50,
            paciencia=5, scheduler=None, acertos_fn=None):
    """
    Treina com validacao a cada epoca, early stopping e (opcional) ajuste da learning rate.
    No fim, o modelo volta para os pesos da melhor epoca.
    Devolve o historico (uma linha por epoca), pra desenhar as curvas.
    """
    parada = EarlyStopping(paciencia=paciencia)
    historico = []

    for epoca in range(1, epocas + 1):
        inicio = time.perf_counter()
        tr = rodar_epoca(modelo, loaders["treino"], loss_fn, device, otimizador, acertos_fn)
        val = rodar_epoca(modelo, loaders["val"], loss_fn, device, None, acertos_fn)
        lr = otimizador.param_groups[0]["lr"]

        linha = {"epoca": epoca, "lr": lr,
                 "loss_treino": tr["loss"], "loss_val": val["loss"]}
        texto = f"Epoca {epoca:3d} | loss treino {tr['loss']:.4f} | loss val {val['loss']:.4f}"
        if acertos_fn is not None:
            linha.update(acc_treino=tr["acc"], acc_val=val["acc"])
            texto += f" | acc treino {tr['acc']:.2%} | acc val {val['acc']:.2%}"
        texto += f" | lr {lr:.1e} | {time.perf_counter() - inicio:.1f}s"
        historico.append(linha)

        # O scheduler olha a loss de validacao: se ela empacar, ele diminui a lr
        if scheduler is not None:
            scheduler.step(val["loss"])

        parar = parada.verificar(val["loss"], modelo, epoca)
        if parada.melhor_epoca == epoca:
            texto += "  * melhor ate agora"
        print(texto)
        if parar:
            print(f"\nEarly stopping: {paciencia} epocas sem melhorar a loss de validacao.")
            break

    parada.restaurar(modelo)
    print(f"Pesos restaurados da epoca {parada.melhor_epoca} (loss val {parada.melhor_loss:.4f}).")
    return historico
