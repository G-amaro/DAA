"""Gera as 21 figuras do relatório a partir dos resultados do projeto.

Correr na raiz do projeto, depois de todos os notebooks e do Ensembles/04:
    python Relatorio/figuras_relatorio.py

Lê os dados, os CSV e as probabilidades de outputs/ e os resultados escritos nos
notebooks. Só volta a treinar o modelo de perfil (Clustering/02), uma vez, para obter
os valores SHAP. Grava em outputs/figuras_relatorio/ e não altera mais nenhum ficheiro.
"""
import ast
import contextlib
import io
import json
import logging
import os
import pickle
import re
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch
from sklearn.metrics import confusion_matrix, f1_score

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from utils import carregar_probas

SAIDA = os.path.join("outputs", "figuras_relatorio")
os.makedirs(SAIDA, exist_ok=True)

# ---------------------------------------------------------------- estilo e auxiliares
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
    "axes.axisbelow": True, "grid.color": "#e3e3e3", "legend.frameon": False, "savefig.dpi": 220,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # sem avisos se a letra Inter não existir
AZUL, LARANJA, CINZA, CLARO, VERMELHO = "#1f5f99", "#d9822b", "#8a8f96", "#a9c9e6", "#c0392b"
LARG = 6.7
K = np.arange(16)
IDADES = ["15-17", "18-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
          "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-84", "85+"]


def gravar(nome):
    plt.savefig(os.path.join(SAIDA, nome + ".png"))
    plt.close()
    print("  ", nome + ".png", flush=True)


def eixo_classes(ax):
    ax.set_xticks(range(0, 16, 3), range(0, 16, 3))
    ax.set_xlabel("Classe de AGE_RANGE")


def linha_55(ax):
    ax.axhline(8.5, color=VERMELHO, ls="--", lw=1)
    ax.axvline(8.5, color=VERMELHO, ls="--", lw=1)


def saidas(notebook):
    """Texto e tabelas que o notebook mostrou quando foi corrido."""
    partes = []
    with open(notebook, encoding="utf-8") as f:
        for c in json.load(f)["cells"]:
            for o in c.get("outputs", []):
                partes += ["".join(o.get("text", [])), "".join(o.get("data", {}).get("text/html", []))]
    return "\n".join(partes)


def procurar(padrao, texto, onde):
    m = re.search(padrao, texto, re.S)
    if m is None:
        raise SystemExit(f"Não encontrei os resultados em {onde}. Corre primeiro esse notebook e grava-o.")
    return m


# ---------------------------------------------------------------- dados
treino = pd.read_csv("datasets/dataset_train.csv", dtype=str, encoding="utf-8")
y = treino["AGE_RANGE"].astype(int).values
probas = {n: carregar_probas(n)[0] for n in (
    "lgbm_fe", "lgbm_ordinal_fe", "ens_final", "lgbm_ordinal_metades_fe", "xgb_metades_fe",
    "lgbm_ordinal_clusters_fe", "xgb_fe")}
prev = {n: P.argmax(1) for n, P in probas.items()}


def modelo_de_perfil():
    """Corre o Clustering/02 até aos valores SHAP, sem deixar que grave ficheiros."""
    cache = os.path.join(SAIDA, "perfil.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    print("A treinar o modelo de perfil (alguns minutos, só na primeira vez)...", flush=True)
    with open("Clustering/02_anomalias_e_caracterizacao.ipynb", encoding="utf-8") as f:
        celulas = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    amb = {"display": lambda *a, **k: None}
    to_csv, savefig = pd.DataFrame.to_csv, plt.savefig
    figsave = matplotlib.figure.Figure.savefig
    os.chdir("Clustering")
    try:
        pd.DataFrame.to_csv = lambda *a, **k: None
        plt.savefig = lambda *a, **k: None
        matplotlib.figure.Figure.savefig = lambda *a, **k: None
        with contextlib.redirect_stdout(io.StringIO()):
            for s in celulas:
                if s.startswith("# Selecionar os 3"):
                    break
                exec("\n".join(l for l in s.split("\n") if not l.lstrip().startswith("%")), amb)
                plt.close("all")
    finally:
        pd.DataFrame.to_csv, plt.savefig = to_csv, savefig
        matplotlib.figure.Figure.savefig = figsave
        os.chdir(ROOT)
    contrib = np.asarray(amb["m_bio_reg"].predict(amb["X_bio"], pred_contrib=True))
    X = amb["X_bio"].reset_index(drop=True)
    res = dict(shap=pd.DataFrame(contrib[:, :-1], columns=X.columns), X=X, prev=np.asarray(amb["preds_bio"]),
               anom=amb["df_anom"].reset_index(drop=True))
    with open(cache, "wb") as f:
        pickle.dump(res, f)
    return res


# ---------------------------------------------------------------- figura 1
def fluxo():
    _, ax = plt.subplots(figsize=(LARG, 2.5))
    ax.set_xlim(-1, 113)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def caixa(x, y0, w, h, titulo, texto, cor):
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=cor, ec="#555", lw=0.8))
        ax.text(x + w / 2, y0 + h - 3.4, titulo, ha="center", va="center", fontsize=8, weight="bold")
        ax.text(x + w / 2, y0 + (h - 5) / 2, texto, ha="center", va="center", fontsize=7)

    caixa(0, 12, 17, 18, "Dados", "10 962 pessoas\nno treino\n3655 no teste", "#efefef")
    caixa(23, 12, 24, 18, "Preparação", "Faltas estruturais\ne reais, escalas,\nfeatures criadas", "#efefef")
    caixa(54, 23, 26, 18, "Competição", "Usa os filtros\nLightGBM ordinal\ne ensemble", "#dbe9f5")
    caixa(54, 1, 26, 18, "Perfil", "Sem os principais\nfiltros nem as variáveis\nsociais mais diretas", "#fbe6d0")
    caixa(87, 23, 25, 18, "Previsão da idade", "16 classes\nMacro F1", "#dbe9f5")
    caixa(87, 1, 25, 18, "Análise do perfil", "Anomalias e SHAP", "#fbe6d0")
    for a, b in (((17, 21), (23, 21)), ((47, 23), (54, 32)), ((47, 19), (54, 10)), ((80, 32), (87, 32)), ((80, 10), (87, 10))):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#555", lw=1))
    gravar("fluxo")


# ---------------------------------------------------------------- figura 2
def alvo():
    n = np.bincount(y)
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.6))
    a.bar(K, n, color=AZUL, width=0.8)
    for k in (1, 10):
        a.text(k, n[k] + 18, n[k], ha="center", fontsize=8)
    a.set_title("a) Pessoas por classe", loc="left")
    a.set_ylabel("Pessoas")
    a.set_ylim(0, 1200)
    a.grid(axis="y")
    base = np.zeros(16)
    for nome, inicio, cor in (("Estudante", "Aluno", "#5aa0d6"), ("Empregado", "Tem um emprego", AZUL),
                              ("Desempregado", "Desempregado", "#f0b46c"), ("Reformado", "Reformado", LARANJA),
                              ("Outra", None, "#c9ccd0")):
        v = treino["MAINSTAT"].str.startswith(inicio, na=False).groupby(y).mean().values * 100 if inicio else 100 - base
        b.bar(K, v, bottom=base, color=cor, width=0.85, label=nome)
        base = base + v
    b.set_title("b) Situação profissional", loc="left")
    b.set_ylabel("% da classe")
    h, l = b.get_legend_handles_labels()
    b.legend(h[::-1], l[::-1], loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7.5, handlelength=1)
    eixo_classes(a)
    eixo_classes(b)
    plt.tight_layout(w_pad=1.5)
    gravar("alvo")


# ---------------------------------------------------------------- figura 3
def filtros():
    aplica = lambda c: ~treino[c].str.contains("Não aplic", na=False)
    mulher = (treino["SEX"] == "Mulher").values
    so = treino["HHTYPE"].str.startswith("Agregado unipessoal", na=False).values
    conta = pd.to_numeric(treino["HH_ACT"], errors="coerce") + pd.to_numeric(treino["HH_INACT"], errors="coerce") > 0
    series = ((aplica("IN20")[mulher].groupby(y[mulher]).mean(), "Contraceção (IN20)\nsó mulheres", CINZA, None, ""),
              (aplica("PC1A").groupby(y).mean(), "Cuidados pessoais (PC1A)\ntodas as pessoas", LARANJA, 8.5, "55 anos"),
              (conta[so].groupby(y[so]).mean(), "Conta em HH_ACT ou\nHH_INACT, vive só", AZUL, 10.5, "65 anos"))
    _, axs = plt.subplots(1, 3, figsize=(LARG, 2.35), sharey=True)
    for ax, (v, titulo, cor, corte, texto) in zip(axs, series):
        ax.plot(v.index, v.values * 100, "-o", color=cor, ms=3.5, lw=1.6)
        ax.set_title(titulo, fontsize=8.5)
        ax.set_ylim(-5, 108)
        ax.grid(axis="y")
        eixo_classes(ax)
        if corte:
            esq = corte > 10
            ax.axvline(corte, color=VERMELHO, ls="--", lw=1)
            ax.text(corte + (-0.4 if esq else 0.4), 50, texto, color=VERMELHO, fontsize=8, ha="right" if esq else "left")
    axs[0].set_ylabel("% a quem se aplica")
    plt.tight_layout(w_pad=1.2)
    gravar("filtros")


# ---------------------------------------------------------------- figura 4
def saude(perfil):
    c = pd.read_csv("outputs/caracterizacao_grupos.csv", encoding="utf-8-sig")
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.4))
    for col, nome, cor in (("Saúde boa ou muito boa (%)", "Saúde boa", AZUL), ("Hipertensão (%)", "Hipertensão", VERMELHO),
                           ("Limitado nas atividades (%)", "Limitação", LARANJA)):
        a.plot(K, c[col], "-o", ms=3.5, color=cor, label=nome)
    a.set_title("a) A saúde muda devagar", loc="left")
    a.set_ylabel("% da classe")
    a.set_ylim(0, 100)
    a.legend(fontsize=7.5)
    n = perfil["X"]["n_doencas"]
    b.boxplot([n[y == k].dropna() for k in K], positions=K, widths=0.62, showfliers=False, patch_artist=True,
              boxprops=dict(facecolor=CLARO, ec="#555", lw=0.7), medianprops=dict(color=LARANJA, lw=2),
              whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    b.set_title("b) As classes sobrepõem-se", loc="left")
    b.set_ylabel("Doenças crónicas")
    for ax in (a, b):
        eixo_classes(ax)
        ax.grid(axis="y")
    plt.tight_layout(w_pad=1.5)
    gravar("saude")


# ---------------------------------------------------------------- figura 5
def informacao_mutua():
    nomes = {"MAINSTAT": "Situação profissional", "MARSTALEGAL": "Estado civil", "IN24": "Ano (IN24)",
             "PARTNERS": "Vive em conjugalidade", "PA7_NAC": "Última mamografia", "JOBSTAT_COD": "Situação na profissão",
             "HATLEVEL": "Escolaridade", "LOCNACE_COD": "Setor de atividade", "JOBISCO_COD": "Profissão",
             "FT_PT": "Tempo completo ou parcial", "AW1": "Faltas por doença", "IN60": "Pergunta a empregados (IN60)",
             "HH_ACT": "Ativos no agregado", "HH_INACT": "Inativos no agregado"}
    m = pd.read_csv("outputs/figuras/informacao_mutua_condicional.csv", index_col=0)
    _, axs = plt.subplots(1, 2, figsize=(LARG, 2.6), sharex=True)
    for ax, col, titulo, cor in zip(axs, m.columns, ("Classes 0 a 8 (menos de 55 anos)", "Classes 9 a 15 (55 ou mais anos)"), (AZUL, LARANJA)):
        v = m[col].nlargest(8)[::-1]
        ax.barh([nomes.get(i, i) for i in v.index], v.values, color=cor, height=0.7)
        for i, q in enumerate(v):
            ax.text(q + 0.005, i, f"{q:.2f}", va="center", fontsize=7.5)
        ax.set_title(titulo)
        ax.set_xlabel("Informação mútua com a classe")
        ax.set_xlim(0, 0.35)
    plt.tight_layout(w_pad=1.5)
    gravar("informacao_mutua")


# ---------------------------------------------------------------- figura 6
def faltas():
    fora = ("PID", "HHID", "AGE_RANGE", "COUNTRY", "REFYEAR", "REFMONTH")
    t = treino[[c for c in treino if c not in fora]]
    na = t.apply(lambda s: s.str.contains("não aplic", case=False, na=False))
    sr = t.apply(lambda s: s.isna() | s.str.contains("sem resposta", case=False, na=False) | (s == "NR"))
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.5))
    a.plot(K, na.mean(axis=1).groupby(y).mean() * 100, "-o", color=LARANJA, ms=4, label="Não aplicável")
    a.plot(K, sr.mean(axis=1).groupby(y).mean() * 100, "-o", color=AZUL, ms=4, label="Sem resposta")
    a.set_title("a) As duas faltas por classe", loc="left")
    a.set_ylabel("% das respostas")
    a.set_ylim(0)
    a.grid(axis="y")
    a.legend(fontsize=8)
    nao = na["AW1"].groupby(y).mean().values * 100
    respondeu = (~na["AW1"] & ~sr["AW1"]).groupby(y).mean().values * 100
    b.bar(K, respondeu, color=AZUL, width=0.85, label="Respondeu")
    b.bar(K, nao, bottom=respondeu, color="#f0b46c", width=0.85, label="Não aplicável")
    b.set_title("b) Exemplo: faltas ao trabalho (AW1)", loc="left")
    b.set_ylabel("% da classe")
    eixo_classes(a)
    eixo_classes(b)
    b.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=1, columnspacing=1)
    plt.tight_layout(w_pad=1.5)
    gravar("faltas")


# ---------------------------------------------------------------- figura 7
def ablacao():
    nomes = {"base (sem sentinela)": "Base", "base + sentinela": "Base com sentinela", "+ ordinais": "+ Ordinais",
             "+ blocos": "+ Blocos", "+ coorte": "+ Coorte", "+ saude_sistemas": "+ Sistemas de saúde",
             "tudo (versão fe)": "Todos os grupos"}
    a = pd.read_csv("outputs/ablacao_features.csv", index_col=0).iloc[::-1]
    pos = range(len(a))
    _, ax = plt.subplots(figsize=(LARG, 2.4))
    ax.errorbar(a["macro_f1"], pos, xerr=a["desvio_folds"], fmt="none", ecolor="#b9bdc3", lw=2)
    ax.scatter(a["macro_f1"], pos, s=38, zorder=3,
               color=[LARANJA if "saude" in i else CINZA if i.startswith("base (") else AZUL for i in a.index])
    ax.axvline(a.loc["base (sem sentinela)", "macro_f1"], color="#888", ls="--", lw=0.9)
    for i, (f, g) in enumerate(zip(a["macro_f1"], a["ganho_vs_base"])):
        ax.text(0.4965, i, f"{f:.4f}" + (f"  (+{g:.4f})" if g else ""), va="center", ha="right", fontsize=7.8)
    ax.set_yticks(pos, [nomes[i] for i in a.index])
    ax.set_xlabel("Macro F1 (média e desvio padrão dos 5 folds)")
    ax.set_ylim(-0.6, 6.6)
    ax.set_xlim(0.448, 0.497)
    ax.grid(axis="x")
    gravar("ablacao")


# ---------------------------------------------------------------- figura 8
def ordinal_exemplo():
    P = probas["lgbm_ordinal_fe"]
    i = np.where((y == 6) & (P.argmax(1) == 6) & (P.max(1) > 0.36) & (P.max(1) < 0.42))[0][0]
    p, m = P[i], int(P[i].argmax())
    passa = 1 - np.cumsum(p)[:-1]
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.5))
    a.step(range(15), passa, where="mid", color=AZUL, lw=1)
    a.scatter(range(15), passa, color=AZUL, s=22, zorder=3)
    a.plot([m - 1, m], [passa[m - 1], passa[m]], "o", color=LARANJA, ms=7, zorder=4)
    a.annotate("maior descida", xy=(m, (passa[m - 1] + passa[m]) / 2), xytext=(m + 2.2, 0.68), fontsize=8,
               arrowprops=dict(arrowstyle="->", color="#555"))
    a.set_title("a) 15 modelos: passa a classe k?", loc="left")
    a.set_xlabel("Limiar k")
    a.set_ylabel("P(y > k)")
    a.set_ylim(-0.03, 1.05)
    a.set_xticks(range(0, 15, 2))
    b.bar(K, p, color=[LARANJA if k == m else CLARO for k in K])
    b.text(m + 0.7, p[m], f"classe {m}, {IDADES[m]} anos", fontsize=8, va="center")
    b.set_title("b) Diferenças: probabilidade de cada classe", loc="left")
    b.set_ylabel("P(y = k)")
    b.set_ylim(0, p.max() * 1.12)
    eixo_classes(b)
    a.grid(axis="y")
    b.grid(axis="y")
    plt.tight_layout(w_pad=1.5)
    gravar("ordinal_exemplo")


# ---------------------------------------------------------------- figura 9
def afinacao():
    txt = saidas("NeuralNetworks/01_redes_neuronais.ipynb")
    mlp = re.findall(r"\(([\d,\s]+)\)\s*alpha=(\S+)\s*->\s*Macro F1\s*=\s*([\d.]+)", txt)
    if not mlp:
        raise SystemExit("Não encontrei a comparação do MLP em NeuralNetworks/01.")
    mlp = sorted((float(f), "(" + ", ".join(re.findall(r"\d+", c)) + f"), {float(a):g}") for c, a, f in mlp)
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.7))
    a.scatter([f for f, _ in mlp], range(len(mlp)), color=[AZUL] * (len(mlp) - 1) + [LARANJA], s=36, zorder=3)
    for i, (f, _) in enumerate(mlp):
        a.text(f + 0.0012, i, f"{f:.3f}", va="center", fontsize=7.5)
    a.set_yticks(range(len(mlp)), [t for _, t in mlp])
    a.set_xlim(0.40, 0.435)
    a.set_title("MLP: camadas e regularização")
    p = pd.read_csv("outputs/pesquisa_ordinal.csv").sort_values("macro_f1")
    pos = range(len(p))
    b.errorbar(p["macro_f1"], pos, xerr=p["desvio_folds"], fmt="none", ecolor="#c9ccd0", lw=2)
    b.scatter(p["macro_f1"], pos, color=[LARANJA if o == "atual" else AZUL for o in p["origem"]], s=36, zorder=3)
    b.set_yticks(pos, [f"{r.n_estimators}, {r.num_leaves}, {r.lr:g}" + (" (usada)" if r.origem == "atual" else "") for r in p.itertuples()])
    b.set_title("LightGBM ordinal: árvores, folhas, taxa")
    for ax in (a, b):
        ax.grid(axis="x")
        ax.set_xlabel("Macro F1")
    plt.tight_layout(w_pad=1.5)
    gravar("afinacao")


# ---------------------------------------------------------------- figura 10
def ordinal():
    _, ax = plt.subplots(figsize=(LARG, 2.5))
    for d, n, cor, nome in ((-0.2, "lgbm_fe", CLARO, "LightGBM multiclasse"), (0.2, "lgbm_ordinal_fe", AZUL, "LightGBM ordinal")):
        ax.bar(K + d, f1_score(y, prev[n], average=None), 0.4, color=cor, label=nome)
    ax.axvline(8.5, color=VERMELHO, ls="--", lw=1)
    ax.text(8.6, 0.88, "55 anos", color=VERMELHO, fontsize=8)
    ax.set_xticks(K, [f"{k}\n{i}" for k, i in enumerate(IDADES)], fontsize=6)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 0.95)
    ax.grid(axis="y")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
    gravar("ordinal")


# ---------------------------------------------------------------- figura 11
def ensemble():
    nb = "Submissao/05_submissao/01_ensemble_final_e_submissao.ipynb"
    pesos = ast.literal_eval(procurar(r"Pesos médios[^{]*(\{.*?\})", saidas(nb), nb)[1])
    nomes = {"lgbm_ordinal_fe": "LightGBM ordinal", "lgbm_ordinal_metades_fe": "Ordinal por metades",
             "xgb_metades_fe": "XGBoost por metades", "lgbm_ordinal_clusters_fe": "Ordinal com clusters",
             "lgbm_fe": "LightGBM multiclasse", "xgb_fe": "XGBoost"}
    pesos = sorted(pesos.items(), key=lambda t: t[1])
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.4))
    a.barh([nomes.get(n, n) for n, _ in pesos], [100 * p for _, p in pesos], color=[AZUL] * (len(pesos) - 1) + [LARANJA], height=0.65)
    for i, (_, p) in enumerate(pesos):
        a.text(100 * p + 1, i, f"{100 * p:.0f}", va="center", fontsize=8)
    a.set_title("a) Peso médio (%)", loc="left")
    a.set_xlim(0, 60)
    ic = pd.read_csv("outputs/limite/intervalos.csv").set_index("comparacao")
    for i, linha, cor in ((1, "lgbm_ordinal_fe - lgbm_fe", LARANJA), (0, "ens_final - lgbm_ordinal_fe", AZUL)):
        r = ic.loc[linha]
        b.plot([r["ic_inf"], r["ic_sup"]], [i, i], color=cor, lw=2.5)
        b.scatter(r["valor"], i, color=cor, s=45, zorder=3)
        b.text(r["valor"], i + 0.17, f"+{r['valor']:.3f}", ha="center", fontsize=8)
    b.axvline(0, color="#555", ls="--", lw=1)
    b.set_yticks((1, 0), ["Ordinal menos\nmulticlasse", "Ensemble menos\nordinal"])
    b.set_ylim(-0.5, 1.5)
    b.set_xlabel("Diferença de Macro F1, intervalo a 95%")
    b.set_title("b) O que melhora de facto", loc="left")
    b.grid(axis="x")
    plt.tight_layout(w_pad=1.2)
    gravar("ensemble")
    ordinal_erra = prev["lgbm_ordinal_fe"] != y
    todos = np.all([prev[n] != y for n, _ in pesos], axis=0)
    print(f"      erros do ordinal comuns aos seis modelos: {100 * todos[ordinal_erra].mean():.0f}%")


# ---------------------------------------------------------------- figura 12
def matriz():
    cm = confusion_matrix(y, prev["ens_final"], normalize="true")
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 3.7), gridspec_kw=dict(width_ratios=[2.5, 1]))
    a.imshow(cm, cmap="Blues", vmin=0, vmax=0.9)
    for i in K:
        for j in K:
            if cm[i, j] >= 0.005:
                a.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 0.5 else "#222")
    linha_55(a)
    a.set_xticks(K)
    a.set_yticks(K)
    a.tick_params(labelsize=7)
    a.spines[:].set_visible(False)
    a.set_xlabel("Classe prevista")
    a.set_ylabel("Classe real")
    a.set_title("a) Matriz de confusão (% por classe real)", loc="left")
    e = np.abs(y - prev["ens_final"])
    d = [(e == k).mean() * 100 for k in range(3)] + [(e >= 3).mean() * 100]
    b.bar(range(4), d, color=[AZUL, CLARO, "#c9ccd0", "#c9ccd0"], width=0.7)
    for i, v in enumerate(d):
        b.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.5)
    b.set_xticks(range(4), ["0", "1", "2", "3+"])
    b.set_xlabel("Classes de diferença")
    b.set_ylabel("% das pessoas")
    b.set_ylim(0, 58)
    b.set_title("b) Tamanho do erro", loc="left")
    plt.tight_layout(w_pad=1.5)
    gravar("matriz")


# ---------------------------------------------------------------- figura 13
def limite():
    m = pd.read_csv("outputs/limite/modelos.csv").set_index("modelo")["macro_f1"]
    c = pd.read_csv("outputs/limite/curva.csv")
    seeds = m[[f"lgb_ord_s{s}" for s in range(5)]]
    x = [*c["pessoas"], round(len(y) * 0.8)]
    f = [*c["macro_f1"], seeds.mean()]
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.9))
    a.plot(x, f, "-o", color=AZUL, ms=5)
    for u, v in zip(x, f):
        a.text(u + 150, v - 0.0095, f"{v:.3f}", fontsize=7.5)
    a.set_title("a) Mais pessoas no treino", loc="left")
    a.set_xlabel("Pessoas usadas em cada treino")
    a.set_ylabel("Macro F1")
    a.set_ylim(0.39, 0.51)
    a.set_xlim(0, 10300)
    a.grid()
    g = [("RealMLP", m.get("realmlp"), CINZA), ("TabM", m.get("tabm"), CINZA), ("CatBoost ordinal", m.get("catboost_ord"), CINZA),
         ("XGBoost ordinal", m["xgb_ordinal"], AZUL), ("Stacking", m[["stacking_None", "stacking_balanced"]].max(), AZUL),
         ("LightGBM ordinal (5 seeds)", seeds.mean(), AZUL), ("Média das 5 seeds", m["media_5_seeds"], AZUL),
         ("Ensemble final", f1_score(y, prev["ens_final"], average="macro"), LARANJA)]
    g = sorted((t for t in g if t[1] is not None), key=lambda t: t[1])
    for i, (n, v, cor) in enumerate(g):
        fim = v
        if n.endswith("(5 seeds)"):
            b.plot([seeds.min(), seeds.max()], [i, i], color="#b9bdc3", lw=3)
            fim = seeds.max()
        b.scatter(v, i, color=cor, s=36, zorder=3)
        b.text(fim + 0.0012, i, f"{v:.3f}", va="center", fontsize=7.5)
    b.set_yticks(range(len(g)), [n for n, *_ in g])
    b.set_xlim(0.462, 0.507)
    b.set_xlabel("Macro F1")
    b.set_title("b) Outros modelos", loc="left")
    b.grid(axis="x")
    plt.tight_layout(w_pad=1.3)
    gravar("limite")


# ---------------------------------------------------------------- figura 14
def perfil_vs_competicao(perfil):
    fig, axs = plt.subplots(1, 2, figsize=(LARG, 3.5), sharey=True)
    for ax, nome, q in zip(axs, ("Competição (ordinal)", "Perfil"), (prev["lgbm_ordinal_fe"], perfil["prev"])):
        im = ax.imshow(confusion_matrix(y, q, labels=K, normalize="true") * 100, cmap="Blues", vmin=0, vmax=80)
        passa = ((q >= 9) != (y >= 9)).mean() * 100
        ax.set_title(f"{nome}\nMacro F1 {f1_score(y, q, average='macro'):.3f}, {passa:.1f}% passam os 55 anos", fontsize=8.5)
        linha_55(ax)
        eixo_classes(ax)
        ax.set_yticks(range(0, 16, 3))
        ax.set_xlabel("Classe prevista")
        ax.spines[:].set_visible(False)
    axs[0].set_ylabel("Classe real")
    fig.colorbar(im, ax=axs, label="% por classe real", fraction=0.022, pad=0.02)
    gravar("perfil")


# ---------------------------------------------------------------- figuras 15 e 18
NOMES_SHAP = {
    "IN63": "Medicação para a hipertensão", "PA1": "Tempo desde a vacina da gripe", "limit_mobilidade": "Limitação da mobilidade",
    "HS1": "Saúde declarada (5 = muito boa)", "DH6": "Consumo de refrigerantes", "CD1G": "Artrose",
    "fragilidade_comum": "Índice de fragilidade", "MD1": "Medicação com receita", "IN65": "Medicação para o colesterol",
    "altura_rel_sexo": "Altura face à média do sexo", "limit_funcional_media": "Limitação funcional média",
    "CD2": "Saúde oral declarada (5 = muito boa)", "PA6_ord": "Tempo desde a colonoscopia",
    "PA3_ord": "Tempo desde a análise ao colesterol", "PA5_ord": "Tempo desde o teste de sangue oculto"}


def shap_global(perfil):
    S, X = perfil["shap"], perfil["X"]
    topo = S.abs().mean().nlargest(12).index[::-1]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(LARG, 3.9))
    for i, c in enumerate(topo):
        s = S[c].values
        v = pd.to_numeric(X[c].astype(object), errors="coerce").values.astype(float)
        h, lim = np.histogram(s, 60)
        densidade = h[np.clip(np.digitize(s, lim) - 1, 0, 59)] / h.max()
        baixo, alto = np.nanpercentile(v, 3), np.nanpercentile(v, 97)
        cor, ok = np.clip((v - baixo) / max(alto - baixo, 1e-9), 0, 1), ~np.isnan(v)
        sc = ax.scatter(s[ok], i + rng.uniform(-0.36, 0.36, ok.sum()) * densidade[ok], c=cor[ok], cmap="coolwarm", s=2.2, lw=0)
    ax.set_yticks(range(12), [NOMES_SHAP.get(c, c) for c in topo])
    ax.axvline(0, color="#888", lw=0.9)
    ax.set_xlabel("Efeito na idade prevista (classes)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["Baixo", "Alto"])
    cb.set_label("Valor da variável", labelpad=-8)
    gravar("shap")


def casos(perfil):
    S, an = perfil["shap"], perfil["anom"]
    _, axs = plt.subplots(1, 2, figsize=(LARG, 2.9), sharex=True)
    for ax, pid, nome in zip(axs, (3214, 9762), ("Perfil mais velho", "Perfil mais novo")):
        i = an.index[an["PID"].astype(float) == pid][0]
        s = S.loc[i]
        s = s[s.abs().nlargest(8).index][::-1]
        ax.barh([NOMES_SHAP.get(c, c).split(" (")[0] for c in s.index], s.values, color=[LARANJA if v > 0 else AZUL for v in s], height=0.68)
        ax.axvline(0, color="#666", lw=0.8)
        ax.set_title(f"{nome} (PID {pid})\nreal {IDADES[y[i]]} anos, prevista {IDADES[int(round(an['idade_esperada'][i]))]}", fontsize=8.3)
        ax.set_xlabel("Efeito na idade (classes)")
        ax.tick_params(axis="y", labelsize=7.4)
        ax.grid(axis="x")
    plt.tight_layout(w_pad=1)
    gravar("casos")


# ---------------------------------------------------------------- figura 16
def anomalias_def(perfil):
    an = perfil["anom"]
    tipo = an["tipo_bio"].values
    d = pd.Series(an["idade_esperada"].values - y)
    x = y + np.random.default_rng(0).uniform(-0.34, 0.34, len(y))
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.9), gridspec_kw=dict(width_ratios=[1.75, 1]))
    for t, cor, nome, s in (("normal", "#c3c8ce", "Restantes", 2), ("mais_velho_que_idade", LARANJA, "Perfil mais velho", 7),
                            ("mais_novo_que_idade", AZUL, "Perfil mais novo", 7)):
        m = tipo == t
        a.scatter(x[m], d[m], s=s, color=cor, lw=0, alpha=0.8, label=nome if t == "normal" else f"{nome} ({m.sum()})")
    a.plot(K, d.groupby(y).median(), color="#222", lw=1.3, label="Mediana da classe")
    for h in (-2, 2):
        a.axhline(h, color=VERMELHO, ls="--", lw=0.9)
    a.set_title("a) Desvio entre idade prevista e real", loc="left")
    a.set_ylabel("Desvio (classes)")
    a.set_ylim(-11, 15.5)
    a.legend(fontsize=7, loc="upper right", ncol=2, markerscale=1.6, handletextpad=0.3, columnspacing=0.8)
    eixo_classes(a)
    ordem, cortes = d.groupby(y).rank(pct=True), [1, 2.5, 5, 7.5, 10]
    for minimo, cor, nome in ((0, CLARO, "Sem mínimo"), (2, AZUL, "Mínimo de 2 classes"), (3, CINZA, "Mínimo de 3 classes")):
        n = [(((ordem >= 1 - c / 100) & (d >= minimo)) | ((ordem <= c / 100) & (d <= -minimo))).sum() for c in cortes]
        b.plot(cortes, n, "-o", color=cor, ms=4, label=nome)
    total = int((tipo != "normal").sum())
    b.scatter(5, total, s=75, facecolors="none", edgecolors=LARANJA, lw=1.8, zorder=4)
    b.annotate(str(total), (5, total), (5.5, total - 130), fontsize=8.5, weight="bold", color=LARANJA)
    b.set_title("b) Efeito dos cortes", loc="left")
    b.set_xlabel("Corte em cada extremo (%)")
    b.set_ylabel("Anomalias")
    b.set_ylim(0)
    b.grid(axis="y")
    b.legend(fontsize=7, loc="upper left")
    plt.tight_layout(w_pad=1.2)
    gravar("anomalias_def")


# ---------------------------------------------------------------- figura 17
def anomalias_saude(perfil):
    tipo = perfil["anom"]["tipo_bio"].values

    def sim(col, positivas, validas):
        s = treino[col]
        return s.isin(positivas).where(s.isin(validas)).astype(float) * 100

    escala = ["Muito bom", "Bom", "Razoável", "Mau", "Muito mau"]
    limitado = ["Limitado mas não severamente", "Severamente limitado"]
    t = pd.DataFrame({
        "Medicação com receita (%)": sim("MD1", ["Sim"], ["Sim", "Não"]),
        "Limitado nas atividades (%)": sim("HS3", limitado, limitado + ["Nada limitado"]),
        "Hipertensão (%)": sim("CD1E", ["Sim"], ["Sim", "Não"]),
        "Saúde boa ou muito boa (%)": sim("HS1", escala[:2], escala)})
    n_doencas = perfil["X"]["n_doencas"].astype(float)
    normais = tipo == "normal"
    esperado = t[normais].groupby(y[normais]).mean()
    esperado_n = n_doencas[normais].groupby(y[normais]).mean()
    _, axs = plt.subplots(1, 2, figsize=(LARG, 2.6), sharey=True)
    for ax, nome, cor, titulo in zip(axs, ("mais_velho_que_idade", "mais_novo_que_idade"), (LARANJA, AZUL),
                                     ("a) Perfil mais velho", "b) Perfil mais novo")):
        m = tipo == nome
        obs, esp = t[m].mean(), esperado.loc[y[m]].mean()
        print(f"      {nome}: doenças {n_doencas[m].mean():.1f}, esperado {esperado_n.loc[y[m]].mean():.1f}")
        for i, c in enumerate(t.columns[::-1]):
            ax.plot([esp[c], obs[c]], [i, i], color="#c9ccd0", lw=3, zorder=1)
            ax.scatter(esp[c], i, color=CINZA, s=42, zorder=2, label="Esperado para a idade" if i == 0 else None)
            ax.scatter(obs[c], i, color=cor, s=42, zorder=3, label="Observado" if i == 0 else None)
            for v in (esp[c], obs[c]):
                maior = v == max(esp[c], obs[c])
                ax.text(v + (3 if maior else -3), i, f"{v:.0f}", va="center", ha="left" if maior else "right", fontsize=8)
        ax.set_yticks(range(4), t.columns[::-1])
        ax.set_xlim(-6, 100)
        ax.set_ylim(-0.5, 3.5)
        ax.set_title(f"{titulo} ({m.sum()} pessoas)", loc="left")
        ax.set_xlabel("% das pessoas")
        ax.grid(axis="x")
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    plt.tight_layout(w_pad=1.2)
    gravar("anomalias_saude")


# ---------------------------------------------------------------- figura 19
def tres_metodos():
    nb = "Clustering/04_autoencoder_anomalias.ipynb"
    txt = saidas(nb)
    por_n = ast.literal_eval(procurar(r"número de métodos que as assinalam: (\{.*?\})", txt, nb)[1])
    linhas = {}
    for l in re.findall(r"<tr>(.*?)</tr>", txt, re.S):
        c = [re.sub("<[^>]+>", "", v).strip() for v in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", l, re.S)]
        if len(c) == 5 and c[0] != "Grupo":
            linhas[c[0]] = (int(c[1]), float(c[2]), float(c[3]))
    if "IsolationForest" not in linhas:
        raise SystemExit(f"Não encontrei a tabela de comparação em {nb}.")
    n_perfil, n_iso = linhas["Perfil, todas"][0], linhas["IsolationForest"][0]
    # Interseções com o autoencoder, a partir das percentagens. O resto obtém-se dos totais.
    tres = por_n[3]
    iso_ae = round(n_iso * linhas["IsolationForest"][1] / 100)
    perfil_ae = sum(round(linhas[g][0] * linhas[g][1] / 100) for g in ("Perfil mais velho", "Perfil mais novo"))
    perfil_iso = por_n[2] - (iso_ae - tres) - (perfil_ae - tres) + tres
    n_ae = por_n[1] + 2 * por_n[2] + 3 * tres - n_perfil - n_iso
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
    a.set_aspect("equal")
    a.axis("off")
    for x, yy, cor in ((-0.55, 0.35, LARANJA), (0.55, 0.35, AZUL), (0, -0.55, "#5b8c5a")):
        a.add_patch(Circle((x, yy), 1, fc=cor, alpha=0.28, ec=cor, lw=1.4))
    for x, yy, n in ((-1.0, 0.6, n_perfil - perfil_iso - perfil_ae + tres), (1.0, 0.6, n_iso - perfil_iso - iso_ae + tres),
                     (0, -1.08, n_ae - iso_ae - perfil_ae + tres), (0, 0.8, perfil_iso - tres), (-0.62, -0.32, perfil_ae - tres),
                     (0.62, -0.32, iso_ae - tres)):
        a.text(x, yy, n, ha="center", va="center", fontsize=9)
    a.text(0, 0.08, tres, ha="center", va="center", fontsize=13, weight="bold")
    a.text(-1.0, 1.42, f"Modelo de perfil\n({n_perfil})", ha="center", va="bottom", fontsize=8, color="#a85f17")
    a.text(1.0, 1.42, f"IsolationForest\n({n_iso})", ha="center", va="bottom", fontsize=8, color=AZUL)
    a.text(0, -1.66, f"Autoencoder ({n_ae})", ha="center", va="top", fontsize=8, color="#3f6b3e")
    a.set_xlim(-1.75, 1.75)
    a.set_ylim(-1.95, 2.0)
    a.set_title("a) Pessoas assinaladas", loc="left")
    grupos = ("Perfil mais novo", "Perfil mais velho", "IsolationForest")
    for i, g in enumerate(grupos):
        for desl, v, cor, nome in ((0.19, linhas[g][1], LARANJA, "Pessoas do grupo"), (-0.19, linhas[g][2], CLARO, "Restantes pessoas")):
            b.barh(i + desl, v, 0.35, color=cor, label=nome if i == 0 else None)
            b.text(v + 0.8, i + desl, f"{v}%", va="center", fontsize=8)
    b.set_yticks(range(3), ["Perfil mais\nnovo", "Perfil mais\nvelho", "Isolation\nForest"])
    b.set_xlim(0, 62)
    b.set_xlabel("% assinalada pelo autoencoder")
    b.set_title("b) Concordância com o autoencoder", loc="left")
    b.legend(fontsize=7.5, loc="lower right")
    b.grid(axis="x")
    plt.tight_layout(w_pad=1)
    gravar("tres_metodos")


# ---------------------------------------------------------------- figura 20
def clusters():
    nb = "Clustering/03 – Divisão em grupos.ipynb"
    s = ast.literal_eval(procurar(r"Silhouette por k: (\{.*?\})", saidas(nb), nb)[1])
    c = pd.read_csv("outputs/perfis_clusters_globais_fe.csv")
    n = len(c)
    _, (a, b) = plt.subplots(1, 2, figsize=(LARG, 2.3))
    a.plot(list(s), list(s.values()), "-o", color=AZUL, ms=4)
    a.plot(n, s[n], "o", color=LARANJA, ms=7)
    a.axhline(0.25, color=VERMELHO, ls="--", lw=1)
    a.text(12.2, 0.257, "0.25, limite para haver estrutura", ha="right", va="bottom", fontsize=7.5, color=VERMELHO)
    a.set_xticks(range(2, 13, 2))
    a.set_ylim(0, 0.3)
    a.set_xlabel("Número de clusters")
    a.set_ylabel("Silhouette")
    a.set_title("a) Grupos mal separados", loc="left")
    a.grid(axis="y")
    p = c["% 55+"].values
    b.bar(range(n), p, color=LARANJA, label="55 ou mais anos")
    b.bar(range(n), 100 - p, bottom=p, color=CLARO, label="Menos de 55")
    b.set_xticks(range(n))
    b.set_xlabel("Cluster")
    b.set_ylabel("%")
    b.set_title("b) Repetem o filtro dos 55 anos", loc="left")
    b.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout(w_pad=1)
    gravar("clusters")


# ---------------------------------------------------------------- figura 21
def grupos():
    M = pd.read_csv("outputs/caracterizacao_grupos.csv", encoding="utf-8-sig").drop(columns=["classe", "Idade", "N"])
    z = (M - M.mean()) / M.std(ddof=0)
    fig, ax = plt.subplots(figsize=(LARG, 5))
    im = ax.imshow(z.T, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    for i, c in enumerate(M):
        casas = 2 if c.startswith("Frag") else 1 if c.startswith(("N.º", "IMC")) else 0
        for j in K:
            ax.text(j, i, f"{M.iloc[j, i]:.{casas}f}", ha="center", va="center", fontsize=6.6,
                    color="white" if abs(z.iloc[j, i]) > 1.6 else "#222")
    for separador in (9, 20):
        ax.axhline(separador - 0.5, color="#222", lw=1.2)
    ax.set_yticks(range(M.shape[1]), M.columns, fontsize=7.4)
    ax.set_xticks(K, [f"{k}\n{i}" for k, i in enumerate(IDADES)], fontsize=6.5)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015, label="Desvios padrão face à média dos grupos")
    gravar("grupos")


if __name__ == "__main__":
    perfil = modelo_de_perfil()
    print("Figuras:")
    fluxo()
    alvo()
    filtros()
    saude(perfil)
    informacao_mutua()
    faltas()
    ablacao()
    ordinal_exemplo()
    afinacao()
    ordinal()
    ensemble()
    matriz()
    limite()
    perfil_vs_competicao(perfil)
    shap_global(perfil)
    anomalias_def(perfil)
    anomalias_saude(perfil)
    casos(perfil)
    tres_metodos()
    clusters()
    grupos()
    print(f"\n21 figuras em {SAIDA}/")
