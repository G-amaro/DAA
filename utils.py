"""Funções partilhadas por todas as pastas do projeto (dados, features, CV, métricas)."""
import os
import re
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=UserWarning)

# Garante que os caminhos funcionam quer corras na raiz DAA/ quer dentro de 01_data_prep/, etc.
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "datasets")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
PROC_DIR = os.path.join(OUT_DIR, "processed")
PROBA_DIR = os.path.join(OUT_DIR, "probas")
FIG_DIR = os.path.join(OUT_DIR, "figuras")
SUB_DIR = os.path.join(ROOT_DIR, "submissoes")

N_CLASSES = 16
CLASSES = np.arange(N_CLASSES)
SEED = 0
FOLDS = 5

IDENT = ["PID", "HHID", "AGE_RANGE"]
ADMIN = ["COUNTRY", "REFYEAR", "REFMONTH"]
PROIBIDAS = ["WGT"]  # coluna proibida pelo enunciado

ESCALAS = [
    {"Nenhuma dificuldade": 0, "Alguma dificuldade": 1, "Muita dificuldade": 2, "Não consegue de todo": 3},
    {"Nunca": 0, "Menos de uma vez por semana": 1, "1 a 3 vezes por semana": 2,
     "4 a 6 vezes por semana": 3, "Uma vez ou mais por dia": 4},
    {"Muito mau": 1, "Mau": 2, "Razoável": 3, "Bom": 4, "Muito bom": 5},
    {"Nada limitado": 0, "Limitado mas não severamente": 1, "Severamente limitado": 2},
    {"1º quintil": 1, "2º quintil": 2, "3º quintil": 3, "4º quintil": 4, "5º quintil": 5},
    {"Nenhuma": 0, "1 ou 2": 1, "3 a 5": 2, "6 ou mais": 3},
    {"Nenhum nível completado": 0, "Básico 1º e 2º ciclo": 1, "Básico 3º ciclo": 2, "Secundário": 3,
     "Pós secundário": 4, "C.T.Superior Profissional": 5, "Bacharelato ou licenciatura 1º ciclo": 6,
     "Licenciatura pré-bolonha ou mestrado 2º ciclo": 7, "Doutoramento": 8},
]


def carregar_dados(pasta=DATA_DIR):
    tr = pd.read_csv(os.path.join(pasta, "dataset_train.csv"), dtype=str).drop(columns=PROIBIDAS, errors="ignore")
    te = pd.read_csv(os.path.join(pasta, "dataset_test_X.csv"), dtype=str).drop(columns=PROIBIDAS, errors="ignore")
    return tr, te


def _tem(s, texto):
    return s.str.contains(texto, case=False, na=False)


def aplicavel(s):
    return ~_tem(s, "não aplic")


def _hhmm_para_min(s):
    num = pd.to_numeric(s, errors="coerce")
    hh = np.floor(num / 100.0)
    mm = num % 100.0
    return (hh * 60.0 + mm).where((mm < 60) & (num >= 0))


def _parse_pa1_meses(pa1, refyear, refmonth):
    ry = pd.to_numeric(refyear, errors="coerce").fillna(2019)
    rm = pd.to_numeric(refmonth, errors="coerce").fillna(10)
    out = pd.Series(np.nan, index=pa1.index)
    s = pa1.fillna("")
    m6 = s.str.match(r"^\d{6}$")
    if m6.any():
        v = pd.to_numeric(s[m6])
        out[m6] = ((ry[m6] - np.floor(v / 100.0)) * 12.0 + (rm[m6] - (v % 100.0))).clip(lower=0)
    m4 = s.str.match(r"^\d{4}$")
    if m4.any():
        out[m4] = ((ry[m4] - pd.to_numeric(s[m4])) * 12.0 + 6.0).clip(lower=0)
    out[s.str.startswith("Há mais de 1 ano")] = 24.0
    out[s == "Nunca"] = 120.0
    return out


def construir_features(df):
    """Constrói features base + sinais temporais e filtros demográficos do inquérito."""
    aplica55 = aplicavel(df["PC1A"])
    trabalha = aplicavel(df["JOBISCO_COD"])
    aplica_contracecao = aplicavel(df["IN20"]) if "IN20" in df.columns else pd.Series(False, index=df.index)
    mulher = (df["SEX"] == "Mulher") if "SEX" in df.columns else pd.Series(False, index=df.index)

    ry = pd.to_numeric(df["REFYEAR"], errors="coerce") if "REFYEAR" in df.columns else pd.Series(2019.0, index=df.index)
    rm = pd.to_numeric(df["REFMONTH"], errors="coerce") if "REFMONTH" in df.columns else pd.Series(10.0, index=df.index)

    X = df.drop(columns=[c for c in IDENT + ADMIN if c in df.columns])

    cols = {}
    for c in X.columns:
        s = X[c]
        sr, na = _tem(s, "sem resposta"), _tem(s, "não aplic")
        real = s.mask(sr | na)
        vals = set(real.dropna().unique())
        if not vals:
            continue
        elif c in ("PE7", "PE9"):
            cols[c] = _hhmm_para_min(real)
        elif c == "PA1":
            cols[c] = _parse_pa1_meses(real, ry, rm)
        elif vals <= {"Sim", "Não"}:
            cols[c] = real.map({"Sim": 1.0, "Não": 0.0})
        elif any(vals <= set(e) for e in ESCALAS):
            esc = next(e for e in ESCALAS if vals <= set(e))
            cols[c] = real.map(esc).astype(float)
        elif pd.to_numeric(real.dropna(), errors="coerce").notna().mean() > 0.9:
            cols[c] = pd.to_numeric(real, errors="coerce")
        else:
            cat = s.mask(sr)
            cols[c] = pd.Series(pd.Categorical(cat, categories=sorted(cat.dropna().unique())), index=s.index)
    X = pd.DataFrame(cols, index=df.index)

    def gnum(c):
        return X[c] if c in X.columns and is_numeric_dtype(X[c]) else pd.Series(np.nan, index=X.index)

    def soma(cs):
        return pd.concat([gnum(c) for c in cs], axis=1).sum(axis=1, min_count=1)

    cd_cols = [c for c in X.columns if c.startswith("CD1")]
    adl = soma(["PC1A", "PC1B", "PC1C", "PC1D", "PC1E"])
    iadl = soma([f"HA1{x}" for x in "ABCDEFG"])
    n_doencas = soma(cd_cols)
    h, w = gnum("BM1"), gnum("BM2")

    X["aplica_55mais"] = aplica55.astype(int)
    X["aplica_contracecao"] = aplica_contracecao.astype(int)
    X["mulher_50_54"] = (mulher & (~aplica_contracecao) & (~aplica55)).astype(int)
    X["trabalha"] = trabalha.astype(int)
    X["trabalha_55mais"] = (trabalha & aplica55).astype(int)
    X["anos_desde_protese"] = (ry - gnum("IN24")).clip(lower=0)
    X["imc"] = w / (h / 100.0) ** 2
    X["n_doencas"] = n_doencas
    X["adl_soma"] = adl
    X["iadl_soma"] = iadl

    deficits = pd.concat([
        (5 - gnum("HS1")) / 4,
        gnum("HS2"),
        gnum("HS3") / 2,
        (n_doencas / 8).clip(upper=1),
        adl / 15,
        iadl / 21,
    ], axis=1)
    X["fragilidade"] = deficits.mean(axis=1)
    return X, aplica55.values


def matriz_numerica(X, max_cat=12, min_na=0.02):
    partes = []
    for c in X.columns:
        s = X[c]
        if str(s.dtype) == "category":
            top = s.value_counts().head(max_cat).index
            s = s.astype(object).where(s.isin(top), "outros").fillna("sem_resposta")
            partes.append(pd.get_dummies(s, prefix=c, dtype=float))
        else:
            na = s.isna()
            if na.mean() >= min_na:
                partes.append(pd.DataFrame({f"{c}__na": na.astype(float)}))
            partes.append(s.fillna(s.median()).astype(float).to_frame(c))
    M = pd.concat(partes, axis=1)
    M = M.loc[:, M.std() > 0]
    return ((M - M.mean()) / M.std()).astype(np.float32)


def carregar_processados(versao="base"):
    suf = "" if versao == "base" else f"_{versao}"
    p = lambda n: os.path.join(PROC_DIR, n)
    meta = pd.read_pickle(p("meta.pkl"))
    d = dict(
        X=pd.read_pickle(p(f"X{suf}.pkl")), Xte=pd.read_pickle(p(f"Xte{suf}.pkl")),
        M=pd.read_pickle(p(f"M{suf}.pkl")), Mte=pd.read_pickle(p(f"Mte{suf}.pkl")),
        y=meta["y"], ap_tr=meta["ap_tr"], ap_te=meta["ap_te"],
        grupos=meta["grupos"], pid_tr=meta["pid_tr"]
    )
    if os.path.exists(p(f"T{suf}.pkl")):
        d["T"], d["Tte"] = pd.read_pickle(p(f"T{suf}.pkl")), pd.read_pickle(p(f"Tte{suf}.pkl"))
    return d


def f1_rapido(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = np.bincount(y[y == p], minlength=N_CLASSES)
    pc = np.bincount(p, minlength=N_CLASSES)
    yc = np.bincount(y, minlength=N_CLASSES)
    den = pc + yc
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def metricas(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "macro_f1": f1_rapido(y, pred),
        "exatidao": float((y == pred).mean()),
        "exatidao_+-1_classe": float((np.abs(y - pred) <= 1).mean()),
    }


def f1_por_classe(y, pred):
    return pd.Series(f1_score(y, pred, labels=CLASSES, average=None, zero_division=0), index=CLASSES, name="f1")


def tabela_resultados(y, probas):
    r = pd.DataFrame({n: metricas(y, P.argmax(1)) for n, P in probas.items()}).T
    return r.sort_values("macro_f1", ascending=False)


def proba16(modelo, X):
    P = modelo.predict_proba(X)
    full = np.zeros((len(X), N_CLASSES))
    full[:, np.asarray(modelo.classes_).astype(int)] = P
    return full


def folds(y, grupos, n_splits=FOLDS, seed=SEED):
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y, groups=grupos))


def por_metades(fit_predict):
    def f(Xtr, ytr, Xte, ap_tr, ap_te):
        P = np.zeros((len(Xte), N_CLASSES))
        for h in (False, True):
            mt, me = ap_tr == h, ap_te == h
            if mt.sum() == 0 or me.sum() == 0:
                continue
            ytr_h = ytr[mt]
            if ytr_h.nunique() > 1:
                P[me] = fit_predict(Xtr[mt], ytr_h.reset_index(drop=True), Xte[me])
            else:
                P[me, int(ytr_h.iloc[0])] = 1.0
        return P
    return f


def oof_e_teste(fit_predict, X, y, Xte, ap_tr, ap_te, divisoes, com_teste=True, verbose=True):
    oof = np.zeros((len(X), N_CLASSES))
    for k, (i_tr, i_va) in enumerate(divisoes, 1):
        oof[i_va] = fit_predict(
            X.iloc[i_tr], y.iloc[i_tr].reset_index(drop=True), X.iloc[i_va], ap_tr[i_tr], ap_tr[i_va]
        )
        if verbose:
            print(f"  fold {k}/{len(divisoes)} feito")
    te = fit_predict(X, y, Xte, ap_tr, ap_te) if com_teste else None
    return oof, te


def sem_metades(fp):
    return lambda Xtr, ytr, Xva, a, b: fp(Xtr, ytr, Xva)


def guardar_probas(nome, oof, te):
    os.makedirs(PROBA_DIR, exist_ok=True)
    np.save(os.path.join(PROBA_DIR, f"oof_{nome}.npy"), oof)
    if te is not None:
        np.save(os.path.join(PROBA_DIR, f"te_{nome}.npy"), te)


def carregar_probas(nome):
    return (
        np.load(os.path.join(PROBA_DIR, f"oof_{nome}.npy")),
        np.load(os.path.join(PROBA_DIR, f"te_{nome}.npy")),
    )


def listar_probas():
    if not os.path.isdir(PROBA_DIR):
        return []
    return sorted(f[4:-4] for f in os.listdir(PROBA_DIR) if f.startswith("oof_"))


def guardar_submissao(nome, pred):
    os.makedirs(SUB_DIR, exist_ok=True)
    caminho = os.path.join(SUB_DIR, f"submission_{nome}.csv")
    pd.DataFrame({"RowId": np.arange(len(pred)), "AGE_RANGE": np.asarray(pred).astype(int)}).to_csv(caminho, index=False)
    return caminho


def guardar_fig(plt, nome):
    os.makedirs(FIG_DIR, exist_ok=True)
    caminho = os.path.join(FIG_DIR, nome)
    plt.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()
    return caminho


# ========================================================================================
# Feature engineering v2 (01_data_prep/02_preparacao_features.ipynb)
# ========================================================================================
_FREQ_ALCOOL = ["Nunca consumiu", "Não consumiu nos", "Menos de uma vez", "Uma vez por mês", "2 a 3 dias por mês",
                "1 a 2 dias por semana", "3 a 4 dias", "5 a 6 dias", "Todos os dias"]
_DESACORDO = ["Totalmente em desacordo", "Em desacordo", "Mais ou menos em desacordo", "Nem de acordo",
              "Mais ou menos de acordo", "De acordo", "Totalmente de acordo"]
_PHQ = ["Nunca", "Vários dias", "Mais do que metade", "Quase todos"]
_DIAS = ["Em nenhum dos dias", "1 dia", "2 dias", "3 dias", "4 dias"]
_COPOS = ["0 bebidas", "1 bebida", "2 bebidas", "3 bebidas", "4 a 5", "6 a 9", "10 a 15", "16 ou mais"]
_MINUTOS = ["10 a 29", "30 a 59", "1 hora a menos", "2 horas a menos", "3 horas ou mais"]

ORDINAIS = {
    **{f"MH1{x}": _PHQ for x in "ABCDEFGH"},
    "PN1": ["Nenhuma", "Muito ligeira", "Ligeira", "Moderada", "Intensa", "Muito intensa"],
    "PN2": ["Nada", "Um pouco", "De forma moderada", "Bastante", "De forma extrema"],
    "AM1": ["Há menos de 6 meses", "6 a menos de 12", "Há 12 meses ou mais", "Nunca"],
    "AM2": ["Há menos de 12 meses", "Há 12 meses ou mais", "Nunca"],
    "AM4": ["Há menos de 12 meses", "Há 12 meses ou mais", "Nunca"],
    "PA2": ["Nos últimos 12 meses", "Entre 1 ano e menos de 3", "Entre 3 anos", "5 anos ou mais", "Nunca"],
    "PA3": ["Nos últimos 12 meses", "Entre 1 ano e menos de 3", "Entre 3 anos", "5 anos ou mais", "Nunca"],
    "PA4": ["Nos últimos 12 meses", "Entre 1 ano e menos de 3", "Entre 3 anos", "5 anos ou mais", "Nunca"],
    "PA5": ["Nos últimos 12 meses", "Entre 1 ano e menos de 2", "Entre 2 anos", "3 anos ou mais", "Nunca"],
    "PA6": ["Nos últimos 12 meses", "Entre 1 ano e menos de 5", "Entre 5 anos", "10 anos ou mais", "Nunca"],
    "PA7_NAC": ["Nos últimos 12 meses", "Entre 1 ano e menos de 2", "Entre 2 anos", "Entre 3 anos", "5 anos ou mais", "Nunca"],
    "PA8_NAC": ["Nos últimos 12 meses", "Entre 1 ano e menos de 2", "Entre 2 anos", "Entre 3 anos", "5 anos ou mais", "Nunca"],
    "IN19": ["Há menos de 10", "Entre 10 anos", "20 anos ou mais", "Nunca"],
    "AL1": _FREQ_ALCOOL, "AL6": _FREQ_ALCOOL,
    "AL2": _DIAS, "AL4": _DIAS, "AL3": _COPOS, "AL5": _COPOS,
    **{c: _DESACORDO for c in ("IN50", "IN51", "IN52", "IN53", "IN54")},
    "SS2": ["Nenhuma preocupação", "Pouca preocupação", "Alguma preocupação", "Muita preocupação"],
    "SS3": ["Muito difícil", "Difícil", "Possível", "Fácil", "Muito fácil"],
    "IC3": ["Menos de 10 horas", "Entre 10 horas", "20 horas ou mais"],
    "IN13": ["Sozinho, sem dificuldade", "Sozinho, mas com dificuldade", "Só com ajuda"],
    "IN18": ["Nunca", "Menos de uma vez", "Algumas vezes", "Todos os dias, apenas antes",
             "Todos os dias, apenas de manhã", "Todos os dias, de manhã e antes", "Todos os dias, de manhã, após"],
    "IN27": ["Não fumou", "Ocasionalmente (menos", "Ocasionalmente (alguns dias por mês",
             "Ocasionalmente (alguns dias por semana", "Diariamente"],
    "IN43": ["Não fuma", "Já fumou", "Fuma ocasionalmente", "Fuma diariamente"],
    "SK6": ["Nunca", "Não, mas já utilizou", "Sim, ocasionalmente", "Sim, diariamente"],
    "SK5": ["Nunca ou quase nunca", "Menos de uma vez", "Pelo menos uma vez", "Diariamente, menos", "Diariamente, 1 hora"],
    "AW2_COD": ["1-7", "8-14", "15-30", "31-180", ">= 181"],
    "PE1": ["Não executa", "Sentada ou em pé", "Em movimento", "Em trabalhos pesados"],
    "PE3": _MINUTOS, "PE5": _MINUTOS,
    **{c: ["Não houve necessidade", "Não", "Sim"] for c in ("UN1A", "UN1B")},
    **{c: ["Não houve necessidade", "Precisou e satisfez", "Precisou e não satisfez"] for c in ("UN2A", "UN2B", "UN2C", "UN2D")},
}


def _ordinal(s, ordem):
    out = pd.Series(np.nan, index=s.index)
    for i, stem in enumerate(ordem):
        out[s.fillna("").str.startswith(stem)] = float(i)
    return out


def _prefixo(c):
    m = re.match(r"[A-Za-z]+", c)
    return m.group(0) if m else c


def masks_faltas(df):
    na = df.apply(lambda s: _tem(s, "não aplic"))
    sr = df.apply(lambda s: _tem(s, "sem resposta"))
    return na, sr


def grupo_ordinais(df, X):
    out = {}
    for c, ordem in ORDINAIS.items():
        if c in df.columns and c in X.columns and str(X[c].dtype) == "category":
            out[f"{c}_ord"] = _ordinal(df[c], ordem)
    O = pd.DataFrame(out, index=df.index)
    phq = [f"MH1{x}_ord" for x in "ABCDEFGH" if f"MH1{x}_ord" in O]
    if phq:
        O["phq8"] = O[phq].sum(axis=1, min_count=len(phq))
        O["phq8_ge10"] = (O["phq8"] >= 10).astype(float).where(O["phq8"].notna())
    if {"PN1_ord", "PN2_ord"} <= set(O):
        O["dor"] = O["PN1_ord"] + O["PN2_ord"]
    un = [c for c in ("UN2A_ord", "UN2B_ord", "UN2C_ord", "UN2D_ord") if c in O]
    if un:
        O["n_necessidades_nao_satisfeitas"] = (O[un] == 2).sum(axis=1)
    return O


def grupo_blocos(df, X, min_cols=4):
    cols = [c for c in df.columns if c not in IDENT + ADMIN]
    na, sr = masks_faltas(df[cols])
    sim = df[cols].apply(lambda s: s == "Sim")
    out = {"n_na_total": na.sum(axis=1), "n_sr_total": sr.sum(axis=1), "n_sim_total": sim.sum(axis=1)}
    grupos = {}
    for c in cols:
        grupos.setdefault(_prefixo(c), []).append(c)
    for p, cs in grupos.items():
        if len(cs) >= min_cols:
            out[f"na_{p}"] = na[cs].sum(axis=1)
            out[f"sim_{p}"] = sim[cs].sum(axis=1)
    return pd.DataFrame(out, index=df.index)


def grupo_coorte(df, X, ap):
    o = {}
    s = lambda c: df[c].fillna("") if c in df.columns else pd.Series("", index=df.index)
    g = lambda c: X[c] if c in X.columns and is_numeric_dtype(X[c]) else pd.Series(np.nan, index=X.index)

    o["sozinho"] = s("HHTYPE").str.startswith("Agregado unipessoal").astype(float)
    o["casal_filhos_pequenos"] = s("HHTYPE").str.contains("filho < 25").astype(float)
    o["filhos_adultos_em_casa"] = s("HHTYPE").str.contains("filhos >= 25").astype(float)
    for nome, txt in {"viuvo": "Viúvo", "solteiro": "Solteiro", "divorciado": "Divorciado", "casado": "Casado"}.items():
        o[nome] = (s("MARSTALEGAL") == txt).astype(float)
    for nome, txt in {"reformado": "Reformado", "estudante": "Aluno", "desempregado": "Desempregado",
                      "domestico": "Ocupa-se", "empregado": "Tem um emprego"}.items():
        o[nome] = s("MAINSTAT").str.startswith(txt).astype(float)

    o["prop_inativos_agregado"] = g("HH_INACT") / g("HHNBPERS_COD").replace(0, np.nan)
    ap_s = pd.Series(ap, index=df.index)
    for c, nome in (("HATLEVEL", "escol_rel_metade"), ("HHINCOME", "rend_rel_metade")):
        v = g(c)
        o[nome] = v - v.groupby(ap_s).transform("mean")

    sexo = s("SEX")
    o["altura_rel_sexo"] = g("BM1") - g("BM1").groupby(sexo).transform("mean")
    o["peso_rel_sexo"] = g("BM2") - g("BM2").groupby(sexo).transform("mean")

    cruz_1 = s("HATLEVEL").str[:18] + "__" + s("MAINSTAT").str[:18]
    cruz_2 = s("MARSTALEGAL").str[:12] + "__" + s("HHTYPE").str[:22]
    o["cruz_escol_stat"] = pd.Categorical(cruz_1, categories=sorted(cruz_1.unique()))
    o["cruz_civil_agreg"] = pd.Categorical(cruz_2, categories=sorted(cruz_2.unique()))
    return pd.DataFrame(o, index=df.index)


def grupo_saude_sistemas(df, X):
    g = lambda c: X[c] if c in X.columns and is_numeric_dtype(X[c]) else pd.Series(np.nan, index=X.index)
    soma = lambda cs: pd.concat([g(c) for c in cs], axis=1).sum(axis=1, min_count=1)
    media = lambda cs: pd.concat([g(c) for c in cs], axis=1).mean(axis=1)
    o = {
        "cd_cardio": soma(["CD1C", "CD1D", "CD1E", "CD1F"]),
        "cd_osteo": soma(["CD1G", "CD1H", "CD1I"]),
        "cd_resp": soma(["CD1A", "CD1B"]),
        "cd_renal_hepat": soma(["CD1L", "CD1N"]),
        "limit_visao_audicao": media(["PL2", "PL4", "PL5"]),
        "limit_mobilidade": media(["PL6", "PL7", "PL9_tot"]),
        "limit_funcional_media": media([c for c in X.columns if c.startswith("PL") and is_numeric_dtype(X[c])] + ["IN8"]),
    }
    O = pd.DataFrame(o, index=X.index)
    O["n_sistemas_doentes"] = (
        (O[["cd_cardio", "cd_osteo", "cd_resp", "cd_renal_hepat"]] > 0).sum(axis=1)
        + (g("CD1J") > 0).astype(int)
        + (g("CD1O") > 0).astype(int)
    )
    return O


def aplicar_sentinela(df, X, valor=-1.0):
    X = X.copy()
    for c in X.columns:
        if c in df.columns and is_numeric_dtype(X[c]) and str(X[c].dtype) != "category":
            m = _tem(df[c], "não aplic")
            if m.any():
                X.loc[m, c] = min(valor, float(X[c].min()) - 1) if X[c].min() < 0 else valor
    return X


def construir_grupos(df, X, ap):
    return {
        "ordinais": grupo_ordinais(df, X),
        "blocos": grupo_blocos(df, X),
        "coorte": grupo_coorte(df, X, ap),
        "saude_sistemas": grupo_saude_sistemas(df, X),
    }


def matriz_arvores(X):
    T = X.copy()
    for c in T.columns:
        if str(T[c].dtype) == "category":
            T[c] = T[c].cat.codes.astype(float)
    return T.astype(np.float32)


def matriz_numerica_v2(X, df, ap, max_cat=12, min_na=0.02):
    na, sr = masks_faltas(df)
    ap = pd.Series(ap, index=X.index)
    partes = []
    for c in X.columns:
        s = X[c]
        if str(s.dtype) == "category":
            top = s.value_counts().head(max_cat).index
            s = s.astype(object).where(s.isin(top), "outros").fillna("sem_resposta")
            partes.append(pd.get_dummies(s, prefix=c, dtype=float))
            continue
        est = na[c] if c in na.columns else pd.Series(False, index=X.index)
        rea = sr[c] if c in sr.columns else pd.Series(False, index=X.index)
        base = s.where(~est)
        med_metade = base.groupby(ap).transform("median").fillna(base.median())
        v = base.fillna(med_metade)
        mu, sd = v.mean(), v.std()
        z = (v - mu) / (sd if sd > 0 else 1.0)
        z[est] = 0.0
        if est.mean() >= min_na:
            partes.append(pd.DataFrame({f"{c}__est": est.astype(float)}))
        if rea.mean() >= min_na:
            partes.append(pd.DataFrame({f"{c}__sr": rea.astype(float)}))
        partes.append(z.to_frame(c))
    M = pd.concat(partes, axis=1)
    M = M.loc[:, M.std() > 0]
    return ((M - M.mean()) / M.std()).astype(np.float32)