# DAA – Previsão do grupo etário (EHIS Portugal 2019)

Projeto de DAA: prever `AGE_RANGE` (16 classes, métrica Macro F1), detetar anomalias de perfil e caracterizar cada grupo etário.

## Estrutura

| Ficheiro | Conteúdo |
|---|---|
| `utils.py` | Código partilhado: carregar dados, features, CV, métricas, guardar probabilidades |
| `01_exploracao.ipynb` | Análise exploratória e informação mútua |
| `02_preparacao.ipynb` | Constrói as features e grava-as em `outputs/processed/` (**correr primeiro**) |
| `02b_feature_engineering.ipynb` | Faltas estruturais vs reais, features novas por grupo, ablação, preparação por modelo → versão `fe` |
| `03_ensembles_arvores.ipynb` | LightGBM, RandomForest, ExtraTrees |
| `04_redes_neuronais.ipynb` | MLP (scikit-learn) |
| `05_clustering.ipynb` | PCA, K-Means, GMM, clusters como features |
| `06_anomalias_caracterizacao.ipynb` | Idade estimada vs declarada; perfil de cada grupo etário |
| `07_submissao.ipynb` | Ensemble das probabilidades guardadas e CSV para o Kaggle |
| `notas.txt` | Registo de decisões e resultados |

## Como correr

```
pip install -r requirements.txt
```
Ordem: `02` → `02b` → `03`, `04`, `05` (qualquer ordem) → `06`, `07`. O `01` é independente. Os notebooks 03, 04 e 05 têm `VERSAO = "fe"` (dados do 02b) ou `"base"` (dados do 02); os resultados da versão `fe` gravam-se com o sufixo `_fe`, e o 07 junta tudo o que estiver em `outputs/probas/`. Correr sempre a partir desta pasta (onde existe `datasets/`).

Cada modelo grava as suas probabilidades em `outputs/probas/` (`oof_<nome>.npy`, `te_<nome>.npy`). Um modelo novo só precisa de chamar `guardar_probas(nome, oof, te)` para aparecer no 07. Cada notebook tem uma flag `RAPIDO` para testar depressa.

Tempos aproximados (2 CPUs): 01 ≈ 10 s · 02 ≈ 10 s · 02b ≈ 10-15 min (ablação) · 03 ≈ 6 min · 04 ≈ 4 min · 05 ≈ 2 min · 06, 07 ≈ segundos.
