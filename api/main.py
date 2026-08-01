"""API FastAPI de demonstração (Etapa 5): recebe os dados de um cliente e
retorna o canal de contato recomendado pela política adaptativa treinada.

Rodar localmente (depois de `python scripts/train.py`):
    uvicorn api.main:app --reload

Exemplo:
    curl -X POST http://127.0.0.1:8000/recommend \\
      -H "Content-Type: application/json" \\
      -d '{"age": 32, "poutcome": "success"}'
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data import age_bucket

ARTIFACT_PATH = ROOT / "artifacts" / "policy.joblib"

app = FastAPI(
    title="Datathon 7MLET — Adaptive Offer Bandit",
    description="Plataforma de experimentação adaptativa: recomenda o canal de contato com maior probabilidade de conversão.",
    version="0.1.0",
)

_artifact: dict | None = None


class CustomerFeatures(BaseModel):
    age: int = Field(..., ge=17, le=100, description="Idade do cliente")
    poutcome: Literal["success", "failure", "nonexistent"] = Field(
        ..., description="Resultado da campanha de contato anterior com esse cliente"
    )
    # Demais campos do perfil do cliente (mesmo schema da base bank-marketing):
    # aceitos para o contrato ficar alinhado ao cliente real, mas a política atual
    # (Thompson Sampling contextual por segmento) só usa age + poutcome — ver
    # src/data.py::make_segment. Se o contexto for enriquecido no futuro, esses
    # campos já estão disponíveis no payload.
    job: Optional[str] = None
    marital: Optional[str] = None
    education: Optional[str] = None
    housing: Optional[str] = None
    loan: Optional[str] = None
    campaign: Optional[int] = None
    pdays: Optional[int] = None
    previous: Optional[int] = None


class RecommendationResponse(BaseModel):
    recommended_arm: str
    expected_conversion_rate: float
    policy_used: str
    segment: str
    explanation: str
    baseline_arm: str


def _load_artifact() -> dict:
    global _artifact
    if _artifact is None:
        if not ARTIFACT_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Artefato de política não encontrado em {ARTIFACT_PATH}. "
                    "Rode `python scripts/train.py` antes de subir a API."
                ),
            )
        _artifact = joblib.load(ARTIFACT_PATH)
    return _artifact


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(customer: CustomerFeatures) -> RecommendationResponse:
    artifact = _load_artifact()
    policies = artifact["policies"]
    primary_policy = policies[artifact["primary_policy"]]
    baseline = policies["baseline"]

    segment_bucket = age_bucket(pd.Series([customer.age])).iloc[0]
    segment = f"{segment_bucket}|{customer.poutcome}"

    result = primary_policy.recommend(segment)
    baseline_arm = baseline.select_arm(segment)

    return RecommendationResponse(
        recommended_arm=result["arm"],
        expected_conversion_rate=round(result["expected_reward"], 4),
        policy_used=result["policy"],
        segment=segment,
        explanation=result["explanation"],
        baseline_arm=baseline_arm,
    )
