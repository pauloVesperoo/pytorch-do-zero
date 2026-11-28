# PyTorch do zero

Trilha prática de machine learning e deep learning em PyTorch, do primeiro tensor até um modelo servido por API. Cada capítulo é um projeto pequeno e completo, com dados reais, treino na GPU e avaliação.

Tudo roda localmente numa **AMD Radeon RX 9060 XT (16 GB)** com **ROCm 7.2** no **WSL2 (Ubuntu 24.04)**.

## Capítulos

| Capítulo | Problema | Técnica | Resultado | Status |
| --- | --- | --- | --- | --- |
| [01](cap01_cnn_cifar10) | Classificar imagens em 10 classes (CIFAR-10) | CNN do zero, data augmentation | 87,9% de acurácia | ✅ |
| [02](cap02_classificacao_airline) | Prever satisfação de passageiros de avião | Rede densa, early stopping, ajuste de learning rate | em andamento | 🟡 |
| 03 | Prever custo de plano de saúde | Regressão | | ⬜ |
| 04 | Imagens com modelo pré-treinado | Transfer learning | | ⬜ |
| 05 | Responder perguntas sobre documentos | LLM local + RAG | | ⬜ |
| 06 | Colocar um modelo no ar | FastAPI + Docker + React | | ⬜ |

## Estrutura

```
pytorch-do-zero/
├── setup/            instalação do ambiente (ROCm + PyTorch no WSL) e testes da GPU
├── comum/            código reaproveitado entre capítulos (loop de treino, early stopping)
├── cap01_cnn_cifar10/
├── cap02_classificacao_airline/
├── dados/            baixado automaticamente (fora do git)
└── resultados/       modelos e históricos de treino (modelos fora do git)
```

## Como rodar

```bash
# 1. Ambiente (uma vez só, em placa AMD no WSL)
bash setup/setup_wsl.sh
source ~/ia-env/bin/activate
pip install -r requirements.txt

# 2. Conferir a GPU
python setup/testar_gpu.py

# 3. Rodar um capítulo (sempre a partir da raiz do projeto)
python -m cap01_cnn_cifar10.treinar --epocas 50
python -m cap02_classificacao_airline.treinar
```

Os scripts rodam com `python -m` a partir da raiz para que todos os capítulos consigam importar a pasta `comum/`.
