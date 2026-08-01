"""Políticas de decisão: baseline determinístico e bandits adaptativos.

Todas as políticas operam sobre um `segment` (string) que resume o contexto
do cliente (ver `src/data.py::make_segment`) e escolhem um `arm` dentre os
canais possíveis (`cellular`, `telephone`).

- BaselinePolicy: regra fixa — sempre recomenda o braço com melhor taxa de
  conversão histórica (sem olhar o contexto). Representa o que a instituição
  faria com uma regra estática / teste A/B encerrado.
- ThompsonSamplingBandit: amostragem bayesiana Beta-Bernoulli por
  (segmento, braço). É como o contexto entra na decisão: cada segmento tem
  sua própria distribuição de crença sobre a taxa de conversão de cada braço.
- EpsilonGreedyBandit: com probabilidade `epsilon` explora um braço
  aleatório; caso contrário explota o braço com maior média observada no
  segmento.
"""

from __future__ import annotations

import numpy as np


class BaselinePolicy:
    """Política determinística: sempre recomenda o melhor braço histórico global."""

    name = "baseline_best_historical_arm"

    def __init__(self, arms: list[str]):
        self.arms = list(arms)
        self.best_arm: str | None = None
        self.conversion_by_arm: dict[str, float] = {}

    def fit(self, df, arm_col: str, target_col: str) -> "BaselinePolicy":
        rates = df.groupby(arm_col)[target_col].mean()
        self.conversion_by_arm = rates.to_dict()
        self.best_arm = rates.idxmax()
        return self

    def select_arm(self, segment: str | None = None) -> str:
        if self.best_arm is None:
            raise RuntimeError("BaselinePolicy precisa ser ajustada com .fit() antes de usar.")
        return self.best_arm

    def update(self, segment: str, arm: str, reward: float) -> None:
        # Baseline é uma regra fixa: não aprende com novas observações.
        return

    def recommend(self, segment: str | None = None) -> dict:
        arm = self.select_arm(segment)
        return {
            "arm": arm,
            "expected_reward": self.conversion_by_arm.get(arm),
            "policy": self.name,
            "explanation": f"Regra fixa: '{arm}' é o braço com maior conversão histórica global.",
        }


class ThompsonSamplingBandit:
    """Thompson Sampling contextual (Beta-Bernoulli por segmento x braço)."""

    name = "thompson_sampling"

    def __init__(self, arms: list[str], alpha0: float = 1.0, beta0: float = 1.0, seed: int = 42):
        self.arms = list(arms)
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.params: dict[str, dict[str, list[float]]] = {}
        self.rng = np.random.default_rng(seed)

    def _ensure_segment(self, segment: str) -> None:
        if segment not in self.params:
            self.params[segment] = {a: [self.alpha0, self.beta0] for a in self.arms}

    def select_arm(self, segment: str) -> str:
        self._ensure_segment(segment)
        samples = {a: self.rng.beta(alpha, beta) for a, (alpha, beta) in self.params[segment].items()}
        return max(samples, key=samples.get)

    def update(self, segment: str, arm: str, reward: float) -> None:
        self._ensure_segment(segment)
        alpha, beta = self.params[segment][arm]
        if reward:
            alpha += 1
        else:
            beta += 1
        self.params[segment][arm] = [alpha, beta]

    def expected_reward(self, segment: str, arm: str) -> float:
        self._ensure_segment(segment)
        alpha, beta = self.params[segment][arm]
        return alpha / (alpha + beta)

    def recommend(self, segment: str) -> dict:
        arm = self.select_arm(segment)
        alpha, beta = self.params[segment][arm]
        return {
            "arm": arm,
            "expected_reward": self.expected_reward(segment, arm),
            "policy": self.name,
            "explanation": (
                f"Thompson Sampling para o segmento '{segment}': posterior Beta(alpha={alpha:.1f}, "
                f"beta={beta:.1f}) do braço '{arm}' amostrou o maior valor entre os braços."
            ),
        }


class EpsilonGreedyBandit:
    """Epsilon-Greedy contextual: explora aleatoriamente com prob. epsilon, senão explota a média por segmento."""

    name = "epsilon_greedy"

    def __init__(self, arms: list[str], epsilon: float = 0.1, seed: int = 42):
        self.arms = list(arms)
        self.epsilon = epsilon
        self.counts: dict[str, dict[str, int]] = {}
        self.sums: dict[str, dict[str, float]] = {}
        self.rng = np.random.default_rng(seed)

    def _ensure_segment(self, segment: str) -> None:
        if segment not in self.counts:
            self.counts[segment] = {a: 0 for a in self.arms}
            self.sums[segment] = {a: 0.0 for a in self.arms}

    def select_arm(self, segment: str) -> str:
        self._ensure_segment(segment)
        if self.rng.random() < self.epsilon:
            return self.arms[self.rng.integers(len(self.arms))]
        means = {a: self.expected_reward(segment, a) for a in self.arms}
        return max(means, key=means.get)

    def update(self, segment: str, arm: str, reward: float) -> None:
        self._ensure_segment(segment)
        self.counts[segment][arm] += 1
        self.sums[segment][arm] += reward

    def expected_reward(self, segment: str, arm: str) -> float:
        self._ensure_segment(segment)
        count = self.counts[segment][arm]
        return self.sums[segment][arm] / count if count > 0 else 0.5

    def recommend(self, segment: str) -> dict:
        arm = self.select_arm(segment)
        return {
            "arm": arm,
            "expected_reward": self.expected_reward(segment, arm),
            "policy": self.name,
            "explanation": (
                f"Epsilon-Greedy (epsilon={self.epsilon}) para o segmento '{segment}': "
                f"braço '{arm}' escolhido por explotação da maior média observada "
                "(ou exploração aleatória, conforme epsilon)."
            ),
        }
