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

# Lista explícita de colunas a excluir no modo "perfil" (evita fugas dos filtros 55+ e 65+)
EXCLUIR_PERFIL = {
    "n_na_total", "n_sr_total",
    "PC1A", "PC1B", "PC1C", "PC1D", "PC1E",
    "HA1A", "HA1B", "HA1C", "HA1D", "HA1E", "HA1F", "HA1G",
    "HH_ACT", "HH_INACT", "prop_inativos_agregado",
    "mulher_50_54", "trabalha_55mais",
    "escol_rel_metade", "rend_rel_metade",
    "adl_soma", "iadl_soma", "fragilidade",
}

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


def carregar_dados(pasta=DATA_DIR):
    tr = pd.read_csv(os.path.join(pasta, "dataset_train.csv"), dtype=str).drop(columns=PROIBIDAS, errors="ignore")
    te = pd.read_csv(os.path.join(pasta, "dataset_test_X.csv"), dtype=str).drop(columns=PROIBIDAS, errors="ignore")
    return tr, te


def _tem(s, texto):
    return s.str.contains(texto, case=False, na=False)


def _tem_sr(s):
    """Identifica falta real: 'Sem resposta' ou 'NR'."""
    return _tem(s, "sem resposta") | (s.fillna("").str.strip().str.upper() == "NR")


def aplicavel(s):
    return ~_tem(s, "não aplic")


def extrair_ap_pc1a(df):
    """Extrai flag booleana 55+ (aplicabilidade de PC1A) e indicação de PC1A observado."""
    ap = aplicavel(df["PC1A"]).values if "PC1A" in df.columns else np.zeros(len(df), dtype=bool)
    pc1a_obs = (
        ~_tem_sr(df["PC1A"]) & ~_tem(df["PC1A"], "não aplic")
    ).values if "PC1A" in df.columns else np.zeros(len(df), dtype=bool)
    return ap, pc1a_obs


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


def _ordinal(s, ordem):
    """Para no primeiro prefixo que corresponde (evita que 'Não houve necessidade' seja reescrito por 'Não')."""
    s_clean = s.fillna("")
    out = pd.Series(np.nan, index=s.index)
    for i, stem in enumerate(ordem):
        mask = out.isna() & s_clean.str.startswith(stem)
        out[mask] = float(i)
    return out


def _prefixo(c):
    m = re.match(r"[A-Za-z]+", c)
    return m.group(0) if m else c


def masks_faltas(df):
    na = df.apply(lambda s: _tem(s, "não aplic"))
    sr = df.apply(_tem_sr)
    return na, sr


# ========================================================================================
# Pipeline orientado a objetos (fit ajustado no treino antes da validação cruzada)
# ========================================================================================

class PreparadorDados:
    """Constrói features base + grupos (opcional) + sentinela (opcional)."""

    def __init__(self, com_grupos=True, com_sentinela=True, valor_sentinela=-1.0, min_cols_bloco=4):
        self.com_grupos = com_grupos
        self.com_sentinela = com_sentinela
        self.valor_sentinela = valor_sentinela
        self.min_cols_bloco = min_cols_bloco

        # Estado aprendido apenas no fit (treino)
        self.col_specs_ = {}         # {col: ("hhmm"|"pa1"|"bin"|"esc"|"num"|"cat", meta)}
        self.cat_categories_ = {}    # {col: list(categories)}
        self.bloco_cols_ = {}        # {prefixo: [cols]}
        self.sentinel_vals_ = {}     # {col: float}
        self.medias_metade_ = {}     # {"HATLEVEL": {False: m0, True: m1}, ...}
        self.medias_sexo_ = {}       # {"BM1": {sexo: m}, "BM2": {sexo: m}}
        self.cruz_categories_ = {}   # {"cruz_escol_stat": [...], "cruz_civil_agreg": [...]}
        self.feature_cols_ = None
        self.grupos_cols_ = {}

    def _base_features(self, df, ap, fit=False):
        aplica55 = pd.Series(ap, index=df.index).astype(bool)
        trabalha = aplicavel(df["JOBISCO_COD"]) if "JOBISCO_COD" in df.columns else pd.Series(False, index=df.index)
        aplica_contracecao = aplicavel(df["IN20"]) if "IN20" in df.columns else pd.Series(False, index=df.index)
        mulher = (df["SEX"] == "Mulher") if "SEX" in df.columns else pd.Series(False, index=df.index)

        ry = pd.to_numeric(df["REFYEAR"], errors="coerce") if "REFYEAR" in df.columns else pd.Series(2019.0, index=df.index)
        rm = pd.to_numeric(df["REFMONTH"], errors="coerce") if "REFMONTH" in df.columns else pd.Series(10.0, index=df.index)

        raw = df.drop(columns=[c for c in IDENT + ADMIN if c in df.columns])
        cols = {}

        if fit:
            self.col_specs_ = {}
            self.cat_categories_ = {}
            for c in raw.columns:
                s = raw[c]
                sr, na = _tem_sr(s), _tem(s, "não aplic")
                real = s.mask(sr | na)
                vals = set(real.dropna().unique())
                if not vals:
                    continue
                if c in ("PE7", "PE9"):
                    self.col_specs_[c] = ("hhmm", None)
                elif c == "PA1":
                    self.col_specs_[c] = ("pa1", None)
                elif vals <= {"Sim", "Não"}:
                    self.col_specs_[c] = ("bin", None)
                elif any(vals <= set(e) for e in ESCALAS):
                    esc = next(e for e in ESCALAS if vals <= set(e))
                    self.col_specs_[c] = ("esc", esc)
                elif pd.to_numeric(real.dropna(), errors="coerce").notna().mean() > 0.9:
                    self.col_specs_[c] = ("num", None)
                else:
                    cat = s.mask(sr)
                    cats = sorted(cat.dropna().unique())
                    self.col_specs_[c] = ("cat", None)
                    self.cat_categories_[c] = cats

        for c, (tipo, meta) in self.col_specs_.items():
            if c not in raw.columns:
                cols[c] = np.nan
                continue
            s = raw[c]
            sr, na = _tem_sr(s), _tem(s, "não aplic")
            real = s.mask(sr | na)
            if tipo == "hhmm":
                cols[c] = _hhmm_para_min(real)
            elif tipo == "pa1":
                cols[c] = _parse_pa1_meses(real, ry, rm)
            elif tipo == "bin":
                cols[c] = real.map({"Sim": 1.0, "Não": 0.0})
            elif tipo == "esc":
                cols[c] = real.map(meta).astype(float)
            elif tipo == "num":
                cols[c] = pd.to_numeric(real, errors="coerce")
            elif tipo == "cat":
                cat = s.mask(sr)
                cols[c] = pd.Series(pd.Categorical(cat, categories=self.cat_categories_[c]), index=s.index)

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

        deficits_comuns = pd.concat([
            (5 - gnum("HS1")) / 4,
            gnum("HS2"),
            gnum("HS3") / 2,
            (n_doencas / 8).clip(upper=1),
        ], axis=1)
        X["fragilidade_comum"] = deficits_comuns.mean(axis=1)
        return X

    def _grupo_ordinais(self, df, X):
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

    def _grupo_blocos(self, df, fit=False):
        cols = [c for c in df.columns if c not in IDENT + ADMIN]
        na, sr = masks_faltas(df[cols])
        sim = df[cols].apply(lambda s: s == "Sim")
        out = {"n_na_total": na.sum(axis=1), "n_sr_total": sr.sum(axis=1), "n_sim_total": sim.sum(axis=1)}
        if fit:
            grupos = {}
            for c in cols:
                grupos.setdefault(_prefixo(c), []).append(c)
            self.bloco_cols_ = {p: cs for p, cs in grupos.items() if len(cs) >= self.min_cols_bloco}
        for p, cs in self.bloco_cols_.items():
            cs_ok = [c for c in cs if c in na.columns]
            if cs_ok:
                out[f"na_{p}"] = na[cs_ok].sum(axis=1)
                out[f"sim_{p}"] = sim[cs_ok].sum(axis=1)
        return pd.DataFrame(out, index=df.index)

    def _grupo_coorte(self, df, X, ap, fit=False):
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
        ap_s = pd.Series(ap, index=df.index).astype(bool)

        for c, nome in (("HATLEVEL", "escol_rel_metade"), ("HHINCOME", "rend_rel_metade")):
            v = g(c)
            if fit:
                self.medias_metade_[c] = v.groupby(ap_s).mean().to_dict()
            m_map = self.medias_metade_[c]
            global_mean = float(np.nanmean(list(m_map.values()))) if m_map else 0.0
            o[nome] = v - ap_s.map(m_map).fillna(global_mean)

        sexo = s("SEX")
        for c, nome in (("BM1", "altura_rel_sexo"), ("BM2", "peso_rel_sexo")):
            v = g(c)
            if fit:
                self.medias_sexo_[c] = v.groupby(sexo).mean().to_dict()
            m_map = self.medias_sexo_[c]
            global_mean = float(np.nanmean(list(m_map.values()))) if m_map else 0.0
            o[nome] = v - sexo.map(m_map).fillna(global_mean)

        cruz_1 = s("HATLEVEL").str[:18] + "__" + s("MAINSTAT").str[:18]
        cruz_2 = s("MARSTALEGAL").str[:12] + "__" + s("HHTYPE").str[:22]
        if fit:
            self.cruz_categories_["cruz_escol_stat"] = sorted(cruz_1.unique())
            self.cruz_categories_["cruz_civil_agreg"] = sorted(cruz_2.unique())
        o["cruz_escol_stat"] = pd.Categorical(cruz_1, categories=self.cruz_categories_["cruz_escol_stat"])
        o["cruz_civil_agreg"] = pd.Categorical(cruz_2, categories=self.cruz_categories_["cruz_civil_agreg"])
        return pd.DataFrame(o, index=df.index)

    def _grupo_saude_sistemas(self, df, X):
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

    def _aplicar_sentinela(self, df, X, fit=False):
        X = X.copy()
        if fit:
            self.sentinel_vals_ = {}
        for c in X.columns:
            base_col = c[:-4] if c.endswith("_ord") else c
            if base_col in df.columns and is_numeric_dtype(X[c]) and str(X[c].dtype) != "category":
                m = _tem(df[base_col], "não aplic")
                if fit and m.any():
                    vmin = X[c].min()
                    sv = min(self.valor_sentinela, float(vmin) - 1.0) if (pd.notna(vmin) and vmin < 0) else self.valor_sentinela
                    self.sentinel_vals_[c] = sv
                if c in self.sentinel_vals_ and m.any():
                    X.loc[m, c] = self.sentinel_vals_[c]
        return X

    def fit(self, df, ap):
        """Aprende metadados apenas no treino e devolve X_tr transformado."""
        X_base = self._base_features(df, ap, fit=True)
        if self.com_grupos:
            grupos = {
                "ordinais": self._grupo_ordinais(df, X_base),
                "blocos": self._grupo_blocos(df, fit=True),
                "coorte": self._grupo_coorte(df, X_base, ap, fit=True),
                "saude_sistemas": self._grupo_saude_sistemas(df, X_base),
            }
            self.grupos_cols_ = {k: list(G.columns) for k, G in grupos.items()}
            X = pd.concat([X_base] + list(grupos.values()), axis=1)
        else:
            self.grupos_cols_ = {}
            X = X_base
        if self.com_sentinela:
            X = self._aplicar_sentinela(df, X, fit=True)
        self.feature_cols_ = list(X.columns)
        return X

    def transform(self, df, ap):
        """Transforma qualquer conjunto (validação/teste) usando apenas o estado do fit."""
        X_base = self._base_features(df, ap, fit=False)
        if self.com_grupos:
            grupos = {
                "ordinais": self._grupo_ordinais(df, X_base),
                "blocos": self._grupo_blocos(df, fit=False),
                "coorte": self._grupo_coorte(df, X_base, ap, fit=False),
                "saude_sistemas": self._grupo_saude_sistemas(df, X_base),
            }
            X = pd.concat([X_base] + list(grupos.values()), axis=1)
        else:
            X = X_base
        if self.com_sentinela:
            X = self._aplicar_sentinela(df, X, fit=False)
        return X[self.feature_cols_]

    def fit_transform(self, df, ap):
        return self.fit(df, ap)

    def transform_T(self, X, valor_sr=-999.0):
        """Matriz numérica com códigos inteiros para RandomForest e ExtraTrees."""
        T = X.copy()
        for c in T.columns:
            if str(T[c].dtype) == "category":
                T[c] = T[c].cat.codes.astype(float)
            elif is_numeric_dtype(T[c]) and valor_sr is not None:
                T[c] = T[c].fillna(valor_sr)
        return T.astype(np.float32)


class TransformadorNumerico:
    """Matriz 100% numérica padronizada."""

    def __init__(self, modo="completo", max_cat=12, min_na=0.02):
        self.modo = modo          # "completo" | "perfil"
        self.max_cat = max_cat
        self.min_na = min_na

        self.top_cats_ = {}
        self.dummy_cols_ = {}
        self.med_metade_ = {}
        self.med_global_ = {}
        self.num_stats_ = {}      # {col: (mean, std)}
        self.add_est_ = set()
        self.add_sr_ = set()
        self.keep_cols_ = None
        self.final_mean_ = None
        self.final_std_ = None

    def _fit_transform_internal(self, X, df, ap, fit=False):
        na, sr = masks_faltas(df)
        ap_s = pd.Series(ap, index=X.index).astype(bool)
        partes = []

        for c in X.columns:
            if self.modo == "perfil" and (
                c.startswith("na_")
                or c.startswith("aplica_")
                or c in EXCLUIR_PERFIL
                or any(c.startswith(p) for p in ("PC1", "HA1"))
            ):
                continue
            s = X[c]
            if str(s.dtype) == "category":
                if fit:
                    self.top_cats_[c] = list(s.value_counts().head(self.max_cat).index)
                top = self.top_cats_[c]
                s_clean = s.astype(object).where(s.isin(top), "outros").fillna("sem_resposta")
                if self.modo == "perfil":
                    s_clean = s_clean.where(
                        ~s_clean.astype(str).str.contains("não aplic", case=False, na=False),
                        "sem_resposta",
                    )
                d = pd.get_dummies(s_clean, prefix=c, dtype=float)
                if fit:
                    self.dummy_cols_[c] = list(d.columns)
                else:
                    d = d.reindex(columns=self.dummy_cols_[c], fill_value=0.0)
                partes.append(d)
                continue

            base_col = c[:-4] if c.endswith("_ord") else c
            est = na[base_col] if base_col in na.columns else pd.Series(False, index=X.index)
            rea = sr[base_col] if base_col in sr.columns else pd.Series(False, index=X.index)
            base = s.where(~est)

            if fit:
                med_g = float(base.median()) if base.notna().any() else 0.0
                self.med_global_[c] = med_g
                self.med_metade_[c] = base.groupby(ap_s).median().to_dict()
            med_g = self.med_global_[c]
            if self.modo == "perfil":
                v = base.fillna(med_g)
            else:
                med_m = ap_s.map(self.med_metade_[c]).fillna(med_g)
                v = base.fillna(med_m)

            if fit:
                mu = float(v.mean())
                sd = float(v.std())
                self.num_stats_[c] = (mu, sd if sd > 0 else 1.0)
            mu, sd = self.num_stats_[c]
            z = (v - mu) / sd
            z[est] = 0.0

            if self.modo == "completo":
                if fit:
                    if est.mean() >= self.min_na:
                        self.add_est_.add(c)
                    if rea.mean() >= self.min_na:
                        self.add_sr_.add(c)
                if c in self.add_est_:
                    partes.append(pd.DataFrame({f"{c}__est": est.astype(float)}, index=X.index))
                if c in self.add_sr_:
                    partes.append(pd.DataFrame({f"{c}__sr": rea.astype(float)}, index=X.index))

            partes.append(z.to_frame(c))

        M = pd.concat(partes, axis=1)
        if fit:
            stds = M.std()
            self.keep_cols_ = list(stds[stds > 0].index)
            M = M[self.keep_cols_]
            self.final_mean_ = M.mean()
            self.final_std_ = M.std().replace(0, 1.0)
        else:
            M = M.reindex(columns=self.keep_cols_, fill_value=0.0)
        return ((M - self.final_mean_) / self.final_std_).astype(np.float32)

    def fit(self, X, df, ap):
        self._fit_transform_internal(X, df, ap, fit=True)
        return self

    def transform(self, X, df, ap):
        return self._fit_transform_internal(X, df, ap, fit=False)

    def fit_transform(self, X, df, ap):
        return self._fit_transform_internal(X, df, ap, fit=True)


# ========================================================================================
# I/O de matrizes processadas, métricas, CV e submissões
# ========================================================================================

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