"""Avaliação offline das políticas via replay (Li et al., 2011 — "unbiased offline evaluation").

Como não temos um simulador de clientes real, avaliamos cada política
reproduzindo o log histórico em ordem: a cada linha, a política escolhe um
braço para o contexto (segmento) daquele cliente. Se o braço escolhido bate
com o braço que foi de fato usado no histórico, o evento é aceito — contamos
a recompensa observada e, se a política aprende, ela é atualizada. Se não
bate, o evento é descartado (não sabemos o que teria acontecido com o outro
braço). Esse método é o padrão para avaliar bandits contra dados logados
sem precisar de simulação sintética.

Limitação documentada: o replay é não-viesado apenas se a política de log
original (como o banco decidiu `contact` historicamente) foi aproximadamente
aleatória dado o contexto. Aqui isso não é garantido — é uma limitação
conhecida e aceitável para fins de comparação didática entre baseline e
bandit, não para uma decisão de produção sem validação adicional.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import ARM_COLUMN, TARGET_COLUMN


def replay_evaluate(
    df: pd.DataFrame,
    policy,
    arm_col: str = ARM_COLUMN,
    target_col: str = TARGET_COLUMN,
    segment_col: str = "segment",
    learn: bool = True,
) -> pd.DataFrame:
    """Roda o replay de uma política sobre o log e retorna a trajetória de conversão acumulada."""
    records = []
    n_matches = 0
    cumulative_reward = 0.0

    for _, row in df.iterrows():
        segment = row[segment_col]
        chosen_arm = policy.select_arm(segment)
        logged_arm = row[arm_col]

        if chosen_arm != logged_arm:
            continue

        reward = float(row[target_col])
        n_matches += 1
        cumulative_reward += reward
        if learn:
            policy.update(segment, chosen_arm, reward)

        records.append(
            {
                "n_matches": n_matches,
                "cumulative_reward": cumulative_reward,
                "conversion_rate": cumulative_reward / n_matches,
            }
        )

    return pd.DataFrame(records)


def summarize(trajectory: pd.DataFrame, n_total_rows: int) -> dict:
    """Resumo final de uma trajetória de replay."""
    if trajectory.empty:
        return {"n_matches": 0, "match_rate": 0.0, "conversion_rate": 0.0}
    last = trajectory.iloc[-1]
    return {
        "n_matches": int(last["n_matches"]),
        "match_rate": last["n_matches"] / n_total_rows,
        "conversion_rate": float(last["conversion_rate"]),
    }


def compare_policies(df: pd.DataFrame, policies: dict[str, object]) -> tuple[dict, dict]:
    """Roda replay para cada política e retorna (trajetórias, resumos)."""
    trajectories, summaries = {}, {}
    for policy_name, policy in policies.items():
        trajectory = replay_evaluate(df, policy)
        trajectories[policy_name] = trajectory
        summaries[policy_name] = summarize(trajectory, len(df))
    return trajectories, summaries


def plot_comparison(trajectories: dict[str, pd.DataFrame], out_path: str) -> str:
    """Plota a taxa de conversão acumulada de cada política ao longo do replay."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for policy_name, trajectory in trajectories.items():
        if trajectory.empty:
            continue
        ax.plot(trajectory["n_matches"], trajectory["conversion_rate"], label=policy_name)

    ax.set_xlabel("Número de eventos aceitos no replay")
    ax.set_ylabel("Taxa de conversão acumulada")
    ax.set_title("Baseline vs. políticas adaptativas — avaliação por replay")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
