# PyTorch do zero

Trilha prática de machine learning e deep learning em PyTorch, do primeiro tensor até um modelo servido por API. Cada capítulo é um projeto pequeno e completo, com dados reais, treino na GPU e avaliação.

Tudo roda localmente numa **AMD Radeon RX 9060 XT (16 GB)** com **ROCm 7.2** no **WSL2 (Ubuntu 24.04)**.

## Capítulos

| Capítulo | Problema | Técnica | Resultado no teste | Status |
| --- | --- | --- | --- | --- |
| [01](cap01_cnn_cifar10) | Classificar imagens em 10 classes (CIFAR-10) | CNN do zero, data augmentation | 87,9% de acurácia | ✅ |
| [02a](cap02_classificacao_airline) | Prever satisfação de passageiros de avião | Rede densa, early stopping, scheduler de learning rate, ajuste de limiar | 96,46% de acurácia, AUC 0,995 | ✅ |
| [02b](cap02_regressao_saude) | Prever custo anual de plano de saúde | Regressão com rede densa, alvo padronizado, comparação com regressão linear | em andamento | 🟡 |
| 03 | Imagens com modelo pré-treinado | Transfer learning | | ⬜ |
| 04 | Responder perguntas sobre documentos | LLM local + RAG | | ⬜ |
| 05 | Colocar um modelo no ar | FastAPI + Docker + React | | ⬜ |

## Estrutura

```
pytorch-do-zero/
├── setup/            instalação do ambiente (ROCm + PyTorch no WSL) e testes da GPU
├── comum/            código reaproveitado entre capítulos (loop de treino, early stopping)
├── cap01_cnn_cifar10/
├── cap02_classificacao_airline/
├── cap02_regressao_saude/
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
python -m cap02_classificacao_airline.avaliar
python -m cap02_regressao_saude.treinar
python -m cap02_regressao_saude.avaliar
```

Os scripts rodam com `python -m` a partir da raiz para que todos os capítulos consigam importar a pasta `comum/`.
