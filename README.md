# Previsão do grupo etário e deteção de anomalias de perfil

Trabalho prático de grupo de Dados e Aprendizagem Automática, Universidade do Minho, 2026/2027.

A partir das respostas de 10 962 residentes em Portugal ao Inquérito Nacional de Saúde de 2019, o projeto responde a três questões:

1. prever o grupo etário de cada pessoa (`AGE_RANGE`, 16 classes, avaliado por Macro F1 no Kaggle);
2. identificar pessoas cujo perfil de saúde não corresponde à idade declarada;
3. caracterizar os 16 grupos etários ao nível socioeconómico e de saúde.

A análise completa está em [`Relatorio/Relatorio.pdf`](Relatorio/Relatorio.pdf).

![Fluxo do projeto](outputs/figuras_relatorio/fluxo.png)

## Resultados

O ensemble final obteve um Macro F1 de **0.4988** em validação cruzada e de **0.49** no Kaggle.

| Modelo | Macro F1 | Exatidão | Exatidão ±1 classe |
|---|---:|---:|---:|
| Ensemble final | 0.4988 | 0.5044 | 0.8812 |
| LightGBM ordinal | 0.4956 | 0.5008 | 0.8853 |
| XGBoost por metades | 0.4745 | 0.4824 | 0.8548 |
| LightGBM multiclasse | 0.4728 | 0.4814 | 0.8541 |
| Rede residual ordinal (PyTorch) | 0.4562 | 0.4551 | 0.8582 |
| MLP | 0.4436 | 0.4528 | 0.8481 |

Os valores referem-se a previsões fora do treino, com 5 folds estratificados. A tabela completa está no relatório.

- **O questionário revela parte da idade.** Algumas perguntas só se fazem a partir dos 55 anos. Por isso existem dois modelos: o de competição usa toda a informação e o de perfil abdica dos principais filtros e das variáveis sociais mais diretas.
- **Respeitar a ordem das classes compensa.** Passar o LightGBM de multiclasse para ordinal aumenta o Macro F1 em 0.023 (intervalo a 95% de 0.014 a 0.032). Com hiperparâmetros iguais e 5 seeds, o ganho médio é de 0.025. O ganho do ensemble sobre o ordinal é de 0.003 e o intervalo inclui o zero.
- **Foram identificadas 820 anomalias de perfil**, 386 com perfil mais velho do que a idade e 434 com perfil mais novo. Destas, 36 são também assinaladas pelo IsolationForest e pelo autoencoder.

O modelo de perfil tem um Macro F1 de 0.2675. Este valor não se compara com os da tabela, porque o modelo serve para estudar desvios e não para competir.

## Instalação

O projeto foi executado em Linux com Python 3.14.

```bash
git clone git@github.com:G-amaro/DAA.git
cd DAA
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O CatBoost não deve ser instalado neste ambiente. Se estiver presente, os notebooks de `Ensembles/` treinam modelos adicionais e os resultados podem mudar.

## Reprodução

### Só a submissão

As probabilidades de cada modelo estão guardadas em `outputs/probas/`. Para gerar o ficheiro do Kaggle sem repetir os treinos, basta correr:

```bash
cd Submissao/05_submissao
jupyter nbconvert --to notebook --execute --inplace 01_ensemble_final_e_submissao.ipynb
```

O resultado é gravado em `submissoes/submission_ens_dirichlet_nested.csv`.

### Todo o projeto

| Passo | Ficheiro | Produz |
|---:|---|---|
| 1 | `data_prep/02_preparacao_features.ipynb` | Versões dos dados em `outputs/processed/` |
| 2 | `Ensembles/01_baselines_e_ablacao.ipynb` | Ablação das variáveis e modelos de árvores |
| 3 | `Ensembles/02_especialistas_e_ordinal.ipynb` | Modelo ordinal, modelos por metades e pesquisa aleatória |
| 4 | `NeuralNetworks/01_redes_neuronais.ipynb` | MLP e rede residual |
| 5 | `Clustering/02_anomalias_e_caracterizacao.ipynb` | Anomalias, SHAP e caracterização dos grupos |
| 6 | `Clustering/03 – Divisão em grupos.ipynb` | Clusters globais e por coorte |
| 7 | `Clustering/04_autoencoder_anomalias.ipynb` | Autoencoder e comparação dos três métodos |
| 8 | `Submissao/05_submissao/01_ensemble_final_e_submissao.ipynb` | Ensemble e ficheiro para o Kaggle |
| 9 | `Ensembles/04_limite_e_intervalos.py` | Intervalos de confiança, curva de aprendizagem e modelos externos |
| 10 | `Ensembles/05_comparacao_ordinal.py` | Ordinal e multiclasse em igualdade de condições, intervalos da ablação |
| 11 | `Relatorio/figuras_relatorio.py` | As 21 figuras do relatório |

Os passos 9 a 11 correm-se na raiz do projeto:

```bash
python Ensembles/04_limite_e_intervalos.py
python Ensembles/05_comparacao_ordinal.py
python Relatorio/figuras_relatorio.py
```

O passo 9 precisa também de `catboost` e `pytabkit`, a instalar num ambiente à parte. Não altera o ensemble nem a submissão.

Os notebooks `data_prep/01_exploracao_graficos.ipynb` e `Ensembles/03_modelos_classicos.ipynb` são independentes desta ordem. O `Clustering/01_clustering_e_perfis.ipynb` é uma primeira versão e grava em alguns dos ficheiros do passo 6, pelo que não deve ser corrido depois dele.

## Estrutura

```
.
├── data_prep/          Exploração dos dados e criação de variáveis
├── Ensembles/          Árvores, boosting, modelo ordinal e modelos clássicos
├── NeuralNetworks/     MLP (scikit-learn) e rede residual (PyTorch)
├── Clustering/         Anomalias, SHAP, clusters e autoencoder
├── Submissao/          Ensemble final
├── Relatorio/          Relatório e script das figuras
├── datasets/           Dados de treino, de teste e exemplo de submissão
├── outputs/            Dados processados, probabilidades, tabelas e figuras
├── submissoes/         Ficheiro enviado para o Kaggle
├── utils.py            Funções comuns a todos os notebooks
├── notas.txt           Registo das decisões ao longo do projeto
└── requirements.txt    Dependências
```

## Convenções

**Versões dos dados.** Carregam-se com `carregar_processados(versao)`.

| Versão | Conteúdo | Utilização |
|---|---|---|
| `base` | Variáveis originais convertidas | Referência da ablação |
| `fe` | `base` com as variáveis criadas | Modelos de competição |
| `perfil` | `fe` sem os principais filtros do questionário | Anomalias e SHAP |

**Probabilidades.** Cada modelo grava `oof_<modelo>.npy` (treino) e `te_<modelo>.npy` (teste) através de `guardar_probas(nome, oof, te)`.

**Validação.** Os modelos do ensemble usam a mesma divisão em 5 folds, definida pela função `folds` em `utils.py`. Os modelos clássicos usam uma divisão própria, com as mesmas pessoas.

## Limitações

- O modelo de perfil ainda contém 13 colunas que refletem perguntas filtradas ou a situação familiar.
- As anomalias assinalam perfis a rever. Não são um diagnóstico.
- As respostas são declaradas pelos próprios e dizem respeito a um só ano, pelo que não é possível separar o efeito da idade do efeito da geração.

## Autores

Grupo GRUPO_MCS_MEI_39

| Nome | Número |
|---|---|
| Diogo Pais | PG64173 |
| Gonçalo Amaro | PG63964 |
| Hugo Araújo Cunha | PG63972 |
| Tomás Barroso Ramalhete | PG65447 |
