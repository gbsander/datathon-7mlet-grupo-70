"""Orquestra o pipeline completo: dados -> baseline -> bandits -> avaliação -> MLflow.

Uso:
    python scripts/train.py

Gera:
    - artifacts/policy.joblib      (políticas treinadas, consumidas pela API)
    - artifacts/comparison.png     (gráfico de conversão acumulada por política)
    - artifacts/golden_set.md      (tabela do golden set com 5 clientes)
    - um run no MLflow local (./mlruns) com params/métricas/artefatos da Etapa 3
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Script headless (sem tela): força o backend "Agg" do matplotlib antes de
# qualquer import que carregue pyplot, para não depender de um display.
# Isolado aqui (em vez de em src/evaluate.py) para não quebrar a exibição
# inline de gráficos quando esses mesmos módulos são usados em um notebook.
import matplotlib

matplotlib.use("Agg")

import joblib
import mlflow

from src.data import ARM_COLUMN, TARGET_COLUMN, load_raw, prepare_dataset, train_test_split_chronological
from src.evaluate import compare_policies, plot_comparison
from src.golden_set import build_golden_report, select_golden_set, to_markdown
from src.policies import BaselinePolicy, EpsilonGreedyBandit, ThompsonSamplingBandit

# Hiperparâmetros (documentados/versionados via MLflow a cada run)
TEST_FRAC = 0.3
TS_ALPHA0, TS_BETA0 = 1.0, 1.0  # prior uniforme Beta(1,1): nenhuma crença inicial sobre o melhor canal
EPSILON = 0.05  # exploração pequena: valores maiores (ex. 0.1+) exploraram demais neste horizonte finito
SEED = 42

ARTIFACTS_DIR = ROOT / "artifacts"
# MLflow >= 3 descontinuou o backend baseado em arquivos puros (./mlruns) em favor de um
# backend sqlite local — ainda 100% local, sem servidor externo, só um arquivo .db.
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "datathon-adaptive-offer-bandit"


def main() -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    print("1/5 - Carregando e preparando a base bank-marketing...")
    df = prepare_dataset(load_raw())
    train_df, test_df = train_test_split_chronological(df, test_frac=TEST_FRAC)
    arms = sorted(df[ARM_COLUMN].unique().tolist())
    print(f"    linhas totais={len(df)} | treino(baseline)={len(train_df)} | avaliação(replay)={len(test_df)}")
    print(f"    braços disponíveis: {arms}")

    print("2/5 - Ajustando baseline e inicializando bandits...")
    baseline = BaselinePolicy(arms).fit(train_df, ARM_COLUMN, TARGET_COLUMN)
    thompson = ThompsonSamplingBandit(arms, alpha0=TS_ALPHA0, beta0=TS_BETA0, seed=SEED)
    epsilon_greedy = EpsilonGreedyBandit(arms, epsilon=EPSILON, seed=SEED)
    policies = {"baseline": baseline, "thompson_sampling": thompson, "epsilon_greedy": epsilon_greedy}
    print(f"    baseline sempre recomenda: '{baseline.best_arm}' "
          f"(conversão histórica: {baseline.conversion_by_arm})")

    print("3/5 - Rodando avaliação por replay (bandits aprendem online, baseline fica fixo)...")
    trajectories, summaries = compare_policies(test_df, policies)
    for name, summary in summaries.items():
        print(f"    {name:>18s} | conversão={summary['conversion_rate']:.4f} "
              f"| eventos aceitos={summary['n_matches']} ({summary['match_rate']:.1%} do replay)")

    baseline_rate = summaries["baseline"]["conversion_rate"]
    uplift = {
        name: (s["conversion_rate"] / baseline_rate - 1) * 100
        for name, s in summaries.items()
        if name != "baseline"
    }
    print(f"    uplift vs. baseline: {uplift}")

    print("4/5 - Gerando plot comparativo e golden set...")
    plot_path = plot_comparison(trajectories, str(ARTIFACTS_DIR / "comparison.png"))

    golden_df = select_golden_set(df, n=5)
    golden_report = build_golden_report(golden_df, policies)
    golden_md = to_markdown(golden_report, list(policies.keys()))
    golden_path = ARTIFACTS_DIR / "golden_set.md"
    golden_path.write_text("# Golden Set — 5 clientes de exemplo\n\n" + golden_md + "\n")
    print(golden_md)

    print("5/5 - Salvando artefato para a API e registrando no MLflow...")
    policy_artifact = {
        "policies": policies,
        "primary_policy": "thompson_sampling",
        "arms": arms,
    }
    policy_path = ARTIFACTS_DIR / "policy.joblib"
    joblib.dump(policy_artifact, policy_path)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="baseline_vs_bandits"):
        mlflow.log_params(
            {
                "dataset": "bank-marketing (henriqueyamahata / UCI bank-additional-full)",
                "arm_column": ARM_COLUMN,
                "target_column": TARGET_COLUMN,
                "arms": ",".join(arms),
                "test_frac": TEST_FRAC,
                "ts_alpha0": TS_ALPHA0,
                "ts_beta0": TS_BETA0,
                "epsilon_greedy_epsilon": EPSILON,
                "n_rows_total": len(df),
                "n_rows_train_baseline": len(train_df),
                "n_rows_eval_replay": len(test_df),
                "seed": SEED,
            }
        )
        for name, summary in summaries.items():
            mlflow.log_metric(f"{name}_conversion_rate", summary["conversion_rate"])
            mlflow.log_metric(f"{name}_match_rate", summary["match_rate"])
            mlflow.log_metric(f"{name}_n_matches", summary["n_matches"])
        for name, value in uplift.items():
            mlflow.log_metric(f"{name}_uplift_vs_baseline_pct", value)

        mlflow.log_artifact(plot_path)
        mlflow.log_artifact(str(golden_path))
        mlflow.log_artifact(str(policy_path))

    print(f"\nOK. Artefato de serving: {policy_path}")
    print(f"OK. Run registrado no MLflow ({MLFLOW_TRACKING_URI}). Rode `mlflow ui` para visualizar.")


if __name__ == "__main__":
    main()
