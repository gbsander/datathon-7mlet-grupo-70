"""Golden Set simplificado: 5 clientes de exemplo com a recomendação de cada política.

Atende a Etapa 4 do desafio — mostra, para um punhado de clientes reais da
base, qual braço (canal) cada política recomendaria e se a decisão faz
sentido dado o contexto (segmento).
"""

from __future__ import annotations

import pandas as pd

from src.data import ARM_COLUMN, TARGET_COLUMN


def select_golden_set(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Seleciona n clientes de segmentos distintos (prioriza os segmentos mais comuns).

    Escolha determinística (sem amostragem aleatória) para que o golden set seja
    sempre o mesmo entre execuções. Reserva 1 vaga para um segmento com
    `poutcome == "success"` (cliente que converteu numa campanha anterior) —
    esses segmentos têm conversão alta em ambos os canais e amostra pequena,
    um bom caso de teste para ver como cada política lida com incerteza.
    """
    top_segments = df["segment"].value_counts().index.tolist()
    success_segments = [s for s in top_segments if s.endswith("|success")]

    rows, seen = [], set()
    for segment in top_segments:
        if len(rows) == n - 1:
            break
        row = df[df["segment"] == segment].iloc[0]
        rows.append(row)
        seen.add(segment)

    for segment in success_segments:
        if segment not in seen:
            rows.append(df[df["segment"] == segment].iloc[0])
            break

    return pd.DataFrame(rows).reset_index(drop=True)


def build_golden_report(golden_df: pd.DataFrame, policies: dict[str, object]) -> pd.DataFrame:
    """Para cada cliente do golden set, aplica todas as políticas e monta um relatório comparativo."""
    records = []
    for _, row in golden_df.iterrows():
        record = {
            "segment": row["segment"],
            "age": row["age"],
            "job": row["job"],
            "poutcome": row["poutcome"],
            "logged_contact": row[ARM_COLUMN],
            "logged_conversion": int(row[TARGET_COLUMN]),
        }
        for policy_name, policy in policies.items():
            result = policy.recommend(row["segment"])
            record[f"{policy_name}_arm"] = result["arm"]
            record[f"{policy_name}_expected_reward"] = round(result["expected_reward"], 3)
            record[f"{policy_name}_explanation"] = result["explanation"]
        records.append(record)
    return pd.DataFrame(records)


def to_markdown(report: pd.DataFrame, policy_names: list[str]) -> str:
    """Formata o relatório do golden set como uma tabela markdown compacta (para README/notebook)."""
    cols = ["segment", "job", "poutcome", "logged_contact", "logged_conversion"]
    for name in policy_names:
        cols.append(f"{name}_arm")
    display_df = report[cols].rename(
        columns={f"{name}_arm": f"{name} → braço" for name in policy_names}
        | {
            "segment": "Segmento",
            "job": "Profissão",
            "poutcome": "Campanha anterior",
            "logged_contact": "Canal histórico",
            "logged_conversion": "Converteu (histórico)",
        }
    )
    return display_df.to_markdown(index=False)


if __name__ == "__main__":
    from src.data import load_raw, prepare_dataset, train_test_split_chronological
    from src.policies import BaselinePolicy, EpsilonGreedyBandit, ThompsonSamplingBandit

    df = prepare_dataset(load_raw())
    train_df, test_df = train_test_split_chronological(df)
    arms = sorted(df[ARM_COLUMN].unique().tolist())

    baseline = BaselinePolicy(arms).fit(train_df, ARM_COLUMN, TARGET_COLUMN)
    ts = ThompsonSamplingBandit(arms)
    eg = EpsilonGreedyBandit(arms, epsilon=0.05)

    from src.evaluate import replay_evaluate

    replay_evaluate(test_df, ts, learn=True)
    replay_evaluate(test_df, eg, learn=True)

    golden = select_golden_set(df, n=5)
    report = build_golden_report(golden, {"baseline": baseline, "thompson_sampling": ts, "epsilon_greedy": eg})
    print(to_markdown(report, ["baseline", "thompson_sampling", "epsilon_greedy"]))
