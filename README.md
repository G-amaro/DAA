# DAA: previsão do grupo etário (Inquérito Nacional de Saúde 2019)

Projeto de Dados e Aprendizagem Automática, Universidade do Minho, 2026/2027. O objetivo é prever `AGE_RANGE` (16 classes, métrica Macro F1), detetar anomalias de perfil e caracterizar cada grupo etário.

## Estrutura

| Ficheiro ou pasta | Conteúdo |
|---|---|
| `utils.py` | Código partilhado: dados, features, folds, métricas e gravação de resultados |
| `datasets/` | Dados de treino e de teste, exemplo de submissão e dicionário de dados |
| `data_prep/01_exploracao_graficos.ipynb` | Análise exploratória e informação mútua |
| `data_prep/02_preparacao_features.ipynb` | Constrói as features e grava-as em `outputs/processed/` |
| `Ensembles/01_baselines_e_ablacao.ipynb` | Ablação das features, Random Forest, Extra Trees, LightGBM e XGBoost |
| `Ensembles/02_especialistas_e_ordinal.ipynb` | Modelos por metades (<55 e 55+), LightGBM ordinal e pesquisa aleatória de hiperparâmetros |
| `Ensembles/03_modelos_classicos.ipynb` | Árvore de decisão, regressão logística e SVM linear |
| `Ensembles/04_limite_e_intervalos.py` | Limite do desempenho e intervalos de confiança. Pede `catboost` e `pytabkit`, a instalar à parte |
| `NeuralNetworks/01_redes_neuronais.ipynb` | MLP (scikit-learn) e rede residual ordinal (PyTorch) |
| `Clustering/01_clustering_e_perfis.ipynb` | PCA, K-Means e GMM, primeira versão |
| `Clustering/02_anomalias_e_caracterizacao.ipynb` | Anomalias de perfil, SHAP e caracterização dos 16 grupos |
| `Clustering/03 – Divisão em grupos.ipynb` | Clusters globais e por coorte, clusters como features |
| `Clustering/04_autoencoder_anomalias.ipynb` | Autoencoder e comparação dos três métodos de anomalias |
| `Submissao/05_submissao/01_ensemble_final_e_submissao.ipynb` | Ensemble final e ficheiro para o Kaggle |
| `outputs/` | Matrizes, probabilidades, tabelas e figuras geradas |
| `submissoes/` | Ficheiros a enviar para o Kaggle |
| `notas.txt` | Registo de decisões e resultados |

## Instalação

```
pip install -r requirements.txt
```

O CatBoost é opcional e não foi usado nos resultados abaixo. Se estiver instalado, os notebooks de `Ensembles/` treinam modelos adicionais e os resultados finais podem mudar.

## Ordem de execução

1. `data_prep/02_preparacao_features.ipynb`
2. `Ensembles/01_baselines_e_ablacao.ipynb`
3. `Ensembles/02_especialistas_e_ordinal.ipynb`
4. `NeuralNetworks/01_redes_neuronais.ipynb`
5. `Clustering/02_anomalias_e_caracterizacao.ipynb`
6. `Clustering/03 – Divisão em grupos.ipynb`
7. `Clustering/04_autoencoder_anomalias.ipynb`
8. `Submissao/05_submissao/01_ensemble_final_e_submissao.ipynb`
9. `Ensembles/04_limite_e_intervalos.py`

Os notebooks `data_prep/01` e `Ensembles/03` são independentes. O `Clustering/01` grava em alguns dos ficheiros do `Clustering/03`, por isso não deve ser corrido depois dele.

Para gerar só a submissão, basta o passo 8, desde que `outputs/probas/` esteja preenchida.

## Versões dos dados

| Versão | Conteúdo | Utilização |
|---|---|---|
| `base` | Variáveis originais convertidas | Referência para a ablação |
| `fe` | `base` com as features criadas | Modelos de competição |
| `perfil` | `fe` sem os principais filtros do questionário | Anomalias |

Cada modelo grava as probabilidades em `outputs/probas/`, com os nomes `oof_<modelo>.npy` e `te_<modelo>.npy`. Um modelo novo só precisa de chamar `guardar_probas(nome, oof, te)` para ficar disponível no ensemble. Se um modelo for abandonado, os seus ficheiros devem ser apagados.

## Resultados principais

Validação cruzada com 5 folds, previsões fora do treino.

| Modelo | Macro F1 | Exatidão | Exatidão ±1 classe |
|---|---|---|---|
| Ensemble final | 0.4988 | 0.5044 | 0.8812 |
| LightGBM ordinal | 0.4956 | 0.5008 | 0.8853 |
| XGBoost por metades | 0.4745 | 0.4824 | 0.8548 |
| LightGBM multiclasse | 0.4728 | 0.4814 | 0.8541 |
| PyTorch residual ordinal | 0.4562 | 0.4551 | 0.8582 |
| MLP | 0.4436 | 0.4528 | 0.8481 |
| Modelo de perfil (anomalias) | 0.2675 | 0.2552 | 0.6322 |
