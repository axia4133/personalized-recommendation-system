"""Local, read-only HTTP serving of a validated historical recommendation bundle."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
import math
import os
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse

from src.serving.bundle import Bundle, BundleError
from src.serving.retrieval import (
    InsufficientHistoryError,
    Recommender,
    UnknownUserError,
)


@dataclass
class HealthResponse:
    status: Literal["ok"]
    model_version: str
    as_of_utc: str
    catalog_movies: int
    supported_users: int
    retrieval: Literal["exact"]


@dataclass
class Recommendation:
    movie_id: int
    title: str
    score: float

    def __post_init__(self):
        if not math.isfinite(self.score):
            raise BundleError("Non-finite ranking score")


@dataclass
class RecommendationsResponse:
    user_id: int
    as_of_utc: str
    model_version: str
    recommendations: list[Recommendation]


def create_app(bundle_path=None):
    """Create an app without reading bundle files until lifespan startup."""

    @asynccontextmanager
    async def lifespan(application):
        application.state.recommender = None
        path = bundle_path if bundle_path is not None else os.environ.get(
            "RECSYS_BUNDLE_PATH", "artifacts/serving/pre20220101-v1"
        )
        bundle = Bundle.load(path)
        try:
            if bundle.manifest["minimum_history"] != 5 or bundle.manifest["maximum_k"] != 100:
                raise BundleError("Bundle eligibility/K policy differs from the HTTP contract")
            application.state.recommender = Recommender(bundle)
            yield
        finally:
            application.state.recommender = None
            bundle.close()

    application = FastAPI(
        title="Historical recommendation API",
        description=(
            "Local static as-of recommendations for existing user IDs only. "
            "The snapshot does not accept new history writes or update after predictions. "
            "Scores are raw ranking scores, not probabilities."
        ),
        lifespan=lifespan,
    )
    application.state.recommender = None

    @application.exception_handler(BundleError)
    async def bundle_error_handler(request: Request, exc: BundleError):
        return JSONResponse(status_code=503, content={"detail": "Recommendation service unavailable"})

    def ready_recommender():
        recommender = application.state.recommender
        if recommender is None:
            raise BundleError("Service is not ready")
        return recommender

    @application.get("/health", response_model=HealthResponse)
    def health():
        manifest = ready_recommender().bundle.manifest
        return HealthResponse(
            status="ok",
            model_version=manifest["model_id"],
            as_of_utc=manifest["as_of_utc"],
            catalog_movies=manifest["catalog_movies"],
            supported_users=manifest["supported_users"],
            retrieval="exact",
        )

    @application.get("/recommendations/{user_id}", response_model=RecommendationsResponse)
    def recommendations(
        user_id: Annotated[int, Path(ge=1, le=2147483647)],
        k: Annotated[int, Query(ge=1, le=100)] = 10,
    ):
        try:
            result = ready_recommender().recommend(user_id, k)
        except UnknownUserError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InsufficientHistoryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return RecommendationsResponse(
            user_id=result["user_id"],
            as_of_utc=result["as_of_utc"],
            model_version=result["model_version"],
            recommendations=[Recommendation(**item) for item in result["recommendations"]],
        )

    return application


app = create_app()
