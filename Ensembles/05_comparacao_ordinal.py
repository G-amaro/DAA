"""Comparação do LightGBM ordinal com o multiclasse em igualdade de condições.

Correr na raiz do projeto, depois do Ensembles/04:  python Ensembles/05_comparacao_ordinal.py
Treina o multiclasse com os mesmos hiperparâmetros do ordinal, com e sem pesos por classe,
e repete a ablação com bootstrap emparelhado. Cada seed é guardada assim que termina, por isso
o script pode ser interrompido e retomado. Grava em outputs/limite/ e não altera o ensemble.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from utils import *

import lightgbm as lgb

SAIDA = os.path.join(OUT_DIR, "limite")
os.makedirs(SAIDA, exist_ok=True)
d, b = carregar_processados("fe"), carregar_processados("base")
y = d["y"].reset_index(drop=True)
yv = y.values
DIV = list(folds(y, d["grupos"]))
COMUNS = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=5.0, n_jobs=-1, verbose=-1)
ORDINAL = dict(n_estimators=320, num_leaves=23, min_child_samples=30, learning_rate=0.04, reg_alpha=1.0, **COMUNS)
ABLACAO = dict(n_estimators=200, num_leaves=23, min_child_samples=35, learning_rate=0.05, **COMUNS)


def oof(nome, X, params, seed, pesos):
    f = os.path.join(SAIDA, f"oof_{nome}.npy")
    if os.path.exists(f):
        return np.load(f)
    t, P = time.time(), np.zeros((len(y), N_CLASSES))
    for tr, va in DIV:
        m = lgb.LGBMClassifier(**params, random_state=seed, class_weight=pesos)
        P[va] = proba16(m.fit(X.iloc[tr], y.iloc[tr]), X.iloc[va])
    np.save(f, P)
    print(f"{nome:28s} {f1_rapido(yv, P.argmax(1)):.4f}  ({time.time() - t:.0f}s)", flush=True)
    return P


def intervalo(za, zb, n=2000):
    """Diferença de Macro F1 entre a e b nas mesmas pessoas reamostradas."""
    rng = np.random.default_rng(0)
    dif = [f1_rapido(yv[i], za[i]) - f1_rapido(yv[i], zb[i]) for i in rng.integers(0, len(yv), (n, len(yv)))]
    return [f1_rapido(yv, za) - f1_rapido(yv, zb), *np.percentile(dif, [2.5, 97.5])]


# 1. Ablação com bootstrap emparelhado
meta = pd.read_pickle(os.path.join(PROC_DIR, "meta.pkl"))
base = list(b["X"].columns)
variantes = {"base": (b["X"], base), "sentinela": (d["X"], base),
             **{g: (d["X"], base + cs) for g, cs in meta["grupos_cols"].items()},
             "tudo": (d["X"], list(d["X"].columns))}
Z = {n: oof("abl_" + n, X[c], ABLACAO, SEED, "balanced").argmax(1) for n, (X, c) in variantes.items()}
linhas = [[f"{n} - base", *intervalo(Z[n], Z["base"])] for n in Z if n != "base"]
linhas += [["saude_sistemas - tudo", *intervalo(Z["saude_sistemas"], Z["tudo"])]]

# 2. Multiclasse com os hiperparâmetros do ordinal, 5 seeds
res = []
for s in range(5):
    o = np.load(os.path.join(SAIDA, f"oof_lgb_ord_s{s}.npy")).argmax(1)
    for nome, pesos in [("sem_pesos", None), ("com_pesos", "balanced")]:
        z = oof(f"multi_{nome}_s{s}", d["X"], ORDINAL, s, pesos).argmax(1)
        res.append([s, nome, f1_rapido(yv, o), f1_rapido(yv, z), *intervalo(o, z)])
res = pd.DataFrame(res, columns=["seed", "multiclasse", "f1_ordinal", "f1_multiclasse", "diferenca", "ic_inf", "ic_sup"])
res.round(4).to_csv(os.path.join(SAIDA, "ordinal_isolado.csv"), index=False)
linhas = pd.DataFrame(linhas, columns=["comparacao", "valor", "ic_inf", "ic_sup"]).round(4)
linhas.to_csv(os.path.join(SAIDA, "ablacao_intervalos.csv"), index=False)
print(linhas.to_string(index=False), "\n", res.round(4).to_string(index=False))
print(res.groupby("multiclasse")[["f1_ordinal", "f1_multiclasse", "diferenca"]].mean().round(4))
