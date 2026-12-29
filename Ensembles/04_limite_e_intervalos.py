"""Verificações da secção "Até onde se pode chegar com estes dados" do relatório.

Correr na raiz do projeto, depois dos notebooks:  python Ensembles/04_limite_e_intervalos.py
Precisa também de catboost e pytabkit. Instalar num ambiente à parte, porque com o
CatBoost instalado os notebooks de Ensembles/ treinam modelos adicionais.
Só lê os resultados existentes. Grava em outputs/limite/ e não altera o ensemble nem a submissão.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from utils import *

import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SAIDA = os.path.join(OUT_DIR, "limite")
os.makedirs(SAIDA, exist_ok=True)
d = carregar_processados("fe")
X, y = d["X"], d["y"].reset_index(drop=True)
yv = y.values
FOLDS_CV = folds(y, d["grupos"])
RES = []


def registar(nome, P):
    z = P.argmax(1)
    RES.append((nome, f1_rapido(yv, z), (z == yv).mean(), (abs(z - yv) <= 1).mean()))
    print(f"{nome:28s} Macro F1 {RES[-1][1]:.4f} | exatidão {RES[-1][2]:.4f} | ±1 {RES[-1][3]:.4f}", flush=True)


def ordinal(faz, A, ya, B):
    """Frank e Hall: 15 modelos binários P(y > k)."""
    ya = np.asarray(ya)
    gt = np.stack([faz(k).fit(A, (ya > k).astype(int)).predict_proba(B)[:, 1] for k in range(15)], 1)
    gt = np.minimum.accumulate(gt, 1)
    P = np.c_[1 - gt[:, 0], gt[:, :-1] - gt[:, 1:], gt[:, -1]]
    return P / P.sum(1, keepdims=True)


def oof(nome, prever, dados=X):
    """Previsões fora do treino, guardadas para não repetir o treino."""
    f = os.path.join(SAIDA, f"oof_{nome}.npy")
    if not os.path.exists(f):
        t, P = time.time(), np.zeros((len(y), 16))
        for i, j in FOLDS_CV:
            P[j] = prever(dados.iloc[i], y.iloc[i], dados.iloc[j])
        np.save(f, P)
        print(f"  {nome}: {(time.time() - t) / 60:.1f} min")
    P = np.load(f)
    registar(nome, P)
    return P


def lgbm(seed):
    return lambda k: lgb.LGBMClassifier(
        objective="binary", n_estimators=320, learning_rate=0.04, num_leaves=23, min_child_samples=30,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=5.0,
        random_state=100 * seed + k, n_jobs=-1, verbose=-1)


def xgbm(k):
    return xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.04, max_depth=5, min_child_weight=10, subsample=0.8,
        colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", enable_categorical=True,
        random_state=k, n_jobs=-1)


# 1. Acaso: o mesmo modelo ordinal com 5 seeds
S = [oof(f"lgb_ord_s{s}", lambda A, b, B, s=s: ordinal(lgbm(s), A, b, B)) for s in range(5)]
registar("media_5_seeds", np.mean(S, 0))

# 2. Outros modelos
xgb_ord = oof("xgb_ordinal", lambda A, b, B: ordinal(xgbm, A, b, B))
base = ["lgbm_ordinal_fe", "xgb_metades_fe", "pytorch_resord_fe", "rf_fe", "mlp_unico_fe"]
Z = np.hstack([np.log(np.clip(carregar_probas(n)[0], 1e-4, 1)) for n in base])
for peso in (None, "balanced"):
    P = np.zeros((len(y), 16))
    for i, j in FOLDS_CV:
        P[j] = LogisticRegression(C=0.01, max_iter=400, class_weight=peso).fit(Z[i], yv[i]).predict_proba(Z[j])
    registar(f"stacking_{peso}", P)

cat = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
num = [c for c in X if c not in cat]
XC = X.copy()
for c in cat:
    XC[c] = np.array([str(v) for v in XC[c]], dtype=object)
XC[num] = XC[num].astype("float32")
novos = {}
try:
    from catboost import CatBoostClassifier

    novos["catboost_ord"] = oof("catboost_ord", lambda A, b, B: ordinal(lambda k: CatBoostClassifier(
        iterations=400, learning_rate=0.05, depth=6, l2_leaf_reg=5, rsm=0.3, cat_features=cat,
        max_ctr_complexity=1, random_seed=k, verbose=0), A, b, B), XC)
    if not hasattr(torch.jit, "script"):  # versões recentes do PyTorch
        torch.jit.script = lambda f=None, *a, **k: f
    from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier

    def rede(classe, **k):
        def f(A, b, B):
            med = A[num].median().fillna(0)
            ind = [c for c in num if A[c].isna().mean() > 0.02]
            g = lambda D: pd.concat([D[cat], D[num].fillna(med), D[ind].isna().astype("float32").add_suffix("_na")], axis=1)
            return classe(device="cpu", random_state=0, verbosity=0, **k).fit(g(A), b.values, cat_col_names=cat).predict_proba(g(B))
        return f

    novos["tabm"] = oof("tabm", rede(TabM_D_Classifier), XC)
    novos["realmlp"] = oof("realmlp", rede(RealMLP_TD_Classifier, n_epochs=64, use_ls=False), XC)
except ImportError as e:
    print("Modelos recentes ignorados:", e)
pd.DataFrame(RES, columns=["modelo", "macro_f1", "exatidao", "exatidao_1"]).round(4).to_csv(os.path.join(SAIDA, "modelos.csv"), index=False)

# 3. Mais pessoas no treino
if "--sem-curva" not in sys.argv:
    curva = []
    for q in (0.1, 0.25, 0.5, 0.75):
        z = np.zeros(len(y), int)
        for i, j in FOLDS_CV:
            a, _ = train_test_split(i, train_size=q, stratify=y.iloc[i], random_state=0)
            z[j] = ordinal(lgbm(0), X.iloc[a], y.iloc[a], X.iloc[j]).argmax(1)
        curva.append((len(a), f1_rapido(yv, z)))
        print("curva", curva[-1], flush=True)
    pd.DataFrame(curva, columns=["pessoas", "macro_f1"]).round(4).to_csv(os.path.join(SAIDA, "curva.csv"), index=False)

# 4. Intervalos de confiança (bootstrap)
Q = {n: carregar_probas(n)[0].argmax(1) for n in ("ens_final", "lgbm_ordinal_fe", "lgbm_fe")}
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
linhas = []
for a, b in (("lgbm_ordinal_fe", "lgbm_fe"), ("ens_final", "lgbm_ordinal_fe")):
    dif = [f1_rapido(yv[k], Q[a][k]) - f1_rapido(yv[k], Q[b][k]) for k in idx]
    linhas.append((f"{a} - {b}", f1_rapido(yv, Q[a]) - f1_rapido(yv, Q[b]), *np.percentile(dif, [2.5, 97.5])))
rng = np.random.default_rng(0)
am = [f1_rapido(yv[k], Q["ens_final"][k]) for k in (rng.integers(0, len(y), 3655) for _ in range(400))]
linhas.append(("ens_final em 3655 pessoas", f1_rapido(yv, Q["ens_final"]), *np.percentile(am, [2.5, 97.5])))
ic = pd.DataFrame(linhas, columns=["comparacao", "valor", "ic_inf", "ic_sup"]).round(4)
ic.to_csv(os.path.join(SAIDA, "intervalos.csv"), index=False)
print(ic.to_string(index=False))
