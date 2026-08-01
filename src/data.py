"""Carrega e prepara a base bank-marketing (UCI / Kaggle henriqueyamahata).

Fonte de dados: mesma tabela do dataset Kaggle
https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing
(bank-additional-full.csv, 41.188 linhas, campanhas de telemarketing de um
banco português). O download é feito diretamente do repositório UCI (mesmo
CSV, sem exigir credenciais Kaggle); se preferir, baixe manualmente o CSV do
Kaggle e salve em data/raw/bank-additional-full.csv antes de rodar.

Framing do desafio:
- braço (arm) do bandit  -> coluna `contact` (canal de contato: cellular/telephone)
- recompensa             -> coluna `y` (cliente assinou o depósito a prazo: yes/no)
- contexto do cliente    -> demais colunas de perfil/campanha, exceto `duration`
  (vazamento temporal: só é conhecida depois da ligação acontecer, então nunca
  estaria disponível no momento da decisão) e `contact` (é a própria ação).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_CSV_PATH = RAW_DIR / "bank-additional-full.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
KAGGLE_DATASET = "henriqueyamahata/bank-marketing"
KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"

ARM_COLUMN = "contact"
TARGET_COLUMN = "y"
LEAKAGE_COLUMNS = ["duration"]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "month",
    "day_of_week",
    "poutcome",
]
NUMERIC_FEATURES = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
CONTEXT_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def download_raw(dest: Path = RAW_CSV_PATH) -> Path:
    """Baixa o CSV bruto do repositório UCI (mesma base do Kaggle) se ainda não existir."""
    if dest.exists():
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Baixando base de {UCI_ZIP_URL} ...")
    try:
        resp = requests.get(UCI_ZIP_URL, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Não foi possível baixar a base automaticamente (sem internet ou UCI "
            "indisponível). Baixe manualmente o CSV do Kaggle em "
            f"{KAGGLE_URL} e salve o arquivo bank-additional-full.csv em "
            f"{dest}"
        ) from exc

    with zipfile.ZipFile(io.BytesIO(resp.content)) as outer_zip:
        with outer_zip.open("bank-additional.zip") as inner_bytes:
            with zipfile.ZipFile(io.BytesIO(inner_bytes.read())) as inner_zip:
                with inner_zip.open("bank-additional/bank-additional-full.csv") as csv_file:
                    dest.write_bytes(csv_file.read())

    print(f"Base salva em {dest}")
    return dest


def load_raw(path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Carrega o CSV bruto (baixa automaticamente se necessário)."""
    if not path.exists():
        download_raw(path)
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    return df


def age_bucket(age: pd.Series) -> pd.Series:
    """Discretiza idade em faixas simples, usadas para segmentar o contexto do bandit."""
    bins = [0, 25, 35, 45, 60, 200]
    labels = ["<=25", "26-35", "36-45", "46-60", "60+"]
    return pd.cut(age, bins=bins, labels=labels, right=True).astype(str)


def make_segment(df: pd.DataFrame) -> pd.Series:
    """Combina faixa etária + resultado da campanha anterior em um segmento único.

    `poutcome` (sucesso/fracasso/inexistente da campanha anterior) é um dos
    preditores mais fortes de conversão nesta base, então é uma escolha
    natural para o contexto do bandit sem precisar de features sintéticas.
    """
    return age_bucket(df["age"]) + "|" + df["poutcome"].astype(str)


def prepare_dataset(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Limpa a base e retorna um DataFrame pronto para baseline/bandit.

    Descarta `duration` (vazamento temporal) e mantém `contact` (arm) e `y`
    (target, convertido para 0/1) junto das features de contexto.
    """
    if df is None:
        df = load_raw()

    df = df.drop(columns=[c for c in LEAKAGE_COLUMNS if c in df.columns]).copy()
    df[TARGET_COLUMN] = (df[TARGET_COLUMN] == "yes").astype(int)
    df["segment"] = make_segment(df)

    keep_cols = CONTEXT_FEATURES + [ARM_COLUMN, TARGET_COLUMN, "segment"]
    df = df[keep_cols].reset_index(drop=True)
    return df


def train_test_split_chronological(df: pd.DataFrame, test_frac: float = 0.3):
    """Split simples preservando a ordem original das linhas (proxy de ordem temporal).

    Não embaralha para que a avaliação por replay (src/evaluate.py) simule
    decisões sendo tomadas na sequência em que o tráfego chegou.
    """
    split_idx = int(len(df) * (1 - test_frac))
    return df.iloc[:split_idx].reset_index(drop=True), df.iloc[split_idx:].reset_index(drop=True)


if __name__ == "__main__":
    raw = load_raw()
    print(f"Linhas brutas: {len(raw)}")
    prepared = prepare_dataset(raw)
    print(f"Linhas preparadas: {len(prepared)}")
    print(prepared.head())
    print("\nTaxa de conversão por arm (contact):")
    print(prepared.groupby(ARM_COLUMN)[TARGET_COLUMN].mean())
