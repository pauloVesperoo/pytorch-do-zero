# PyTorch do zero

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![ROCm](https://img.shields.io/badge/AMD%20ROCm-7.2-ED1C24?style=flat-square&logo=amd&logoColor=white)
![WSL](https://img.shields.io/badge/WSL2-Ubuntu%2024.04-E95420?style=flat-square&logo=ubuntu&logoColor=white)

Trilha prática de deep learning em PyTorch, do primeiro tensor até um modelo servido por API. Cada capítulo é um projeto completo, com dados reais, treino na GPU, avaliação honesta num conjunto de teste separado e comparação com uma referência simples.

Tudo é treinado **localmente**, numa AMD Radeon RX 9060 XT (16 GB) com ROCm no WSL2, sem Colab.

## Resultados

| Capítulo | Problema | Dados | Resultado no teste |
| --- | --- | --- | --- |
| [01 · CNN do zero](cap01_cnn_cifar10) | Classificar imagens em 10 classes | CIFAR-10 (60 mil imagens) | **87,9%** de acurácia |
| [02a · Classificação tabular](cap02_classificacao_airline) | Prever a satisfação de passageiros de avião | Airline Passenger Satisfaction (130 mil passageiros) | **96,46%** de acurácia, **AUC 0,995** |
| [02b · Regressão](cap02_regressao_saude) | Prever o custo anual de um plano de saúde | Medical Cost Personal (1.338 pessoas) | Erro médio de **US$ 2.321**, **R² 0,869** (regressão linear: R² 0,755) |
| 03 · Transfer learning | Imagens com um modelo pré-treinado | | em breve |
| 04 · LLM local + RAG | Responder perguntas com base em documentos | | em breve |
| 05 · Produção | Servir um modelo com API, Docker e interface | | em breve |

<table>
<tr>
<td><img src="resultados/cap02_matriz_confusao.png" alt="Matriz de confusão da classificação de passageiros"></td>
<td><img src="resultados/cap02_saude_real_x_previsto.png" alt="Custo real x previsto, colorido por fumante"></td>
</tr>
<tr>
<td align="center">Satisfação de passageiros: matriz de confusão no teste</td>
<td align="center">Plano de saúde: custo real x previsto (os maiores erros estão nos fumantes)</td>
</tr>
</table>

## O que este projeto mostra

- **O treino escrito à mão.** Em vez de um `.fit()` pronto, o [`comum/treino.py`](comum/treino.py) implementa o loop de treino, a validação por época, o **early stopping** com restauração dos melhores pesos e o **ajuste automático da learning rate**. O mesmo motor treina a classificação e a regressão sem mudar uma linha.
- **Avaliação sem vazamento de dados.** Divisão treino / validação / teste (70/15/15, estratificada na classificação), `StandardScaler` ajustado só no treino, e o teste olhado uma única vez, no fim.
- **Decisões medidas, não supostas.** O limiar de classificação é escolhido na validação e conferido no teste; a rede de regressão é comparada com chutar a média e com uma regressão linear antes de ser considerada útil.
- **Paridade com Keras.** Os modelos do capítulo 2 reproduzem uma versão anterior em TensorFlow/Keras ([ia-labs](https://github.com/pauloVesperoo/ia-labs)) e chegam ao mesmo resultado ou melhor, o que confere a implementação.
- **Código organizado como projeto.** Dados, modelo, treino e avaliação em arquivos separados, executados como módulos a partir da raiz.

## Estrutura

```
pytorch-do-zero/
├── comum/                        motor de treino e Dataset genérico, usados por todos os capítulos
├── cap01_cnn_cifar10/            CNN do zero + notebook de análise (matriz de confusão, filtros, feature maps)
├── cap02_classificacao_airline/  dados.py · modelo.py · treinar.py · avaliar.py
├── cap02_regressao_saude/        dados.py · modelo.py · treinar.py · avaliar.py
├── setup/                        instalação do ROCm + PyTorch no WSL e testes da GPU
└── resultados/                   históricos de treino, métricas e gráficos
```

## Como rodar

```bash
# 1. Ambiente (GPU AMD no WSL2 com Ubuntu 24.04)
bash setup/setup_wsl.sh
source ~/ia-env/bin/activate
pip install -r requirements.txt
python setup/testar_gpu.py

# 2. Capítulos (sempre a partir da raiz do projeto)
python -m cap01_cnn_cifar10.treinar --epocas 50

python -m cap02_classificacao_airline.treinar
python -m cap02_classificacao_airline.avaliar

python -m cap02_regressao_saude.treinar
python -m cap02_regressao_saude.avaliar
```

Os dados são baixados automaticamente na primeira execução (`torchvision` e `kagglehub`). Com GPU NVIDIA ou só CPU, basta instalar o PyTorch pelo [site oficial](https://pytorch.org/get-started/locally/) em vez de rodar o `setup_wsl.sh`: o código é o mesmo.
