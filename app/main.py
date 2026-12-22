"""HTTP-сервис: POST /predict, GET /health, GET /version."""

import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from app.classifier import Prediction, classify, load_config
from app.llm import FakeClient, InvalidModelOutput, LLMError, LLMTimeout, VLLMClient


class Ticket(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Answer(Prediction):
    request_id: str
    version: str


def make_client(config):
    if os.getenv("LLM_BACKEND", "vllm") == "fake":
        return FakeClient()
    return VLLMClient(config.llm_url, timeout=float(os.getenv("LLM_TIMEOUT_S", "30")))


def create_app(client=None) -> FastAPI:
    config = load_config(os.getenv("APP_CONFIG", "configs/v2.yaml"))
    client = client or make_client(config)
    model = "fake" if isinstance(client, FakeClient) else config.model
    app = FastAPI(title="Ticket Router")

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        request.state.id = uuid.uuid4().hex
        request.state.log = {}
        status = 500  # останется, если обработчик упадёт
        start = time.perf_counter()
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            print(json.dumps({
                "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "request_id": request.state.id,
                "path": request.url.path,
                "status": status,
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                "version": config.version,
                "model": model,
                **request.state.log,
            }, ensure_ascii=False), flush=True)

    @app.exception_handler(LLMError)
    def model_error(request: Request, error: LLMError):
        status = {LLMTimeout: 504, InvalidModelOutput: 502}.get(type(error), 503)
        request.state.log["error"] = type(error).__name__
        return JSONResponse({"error": type(error).__name__, "request_id": request.state.id}, status)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/version")
    def version():
        return {"version": config.version, "model": model, "prompt_file": config.prompt_file}

    @app.post("/predict")
    def predict(ticket: Ticket, request: Request) -> Answer:
        request.state.log["text_length"] = len(ticket.text)
        prediction, usage = classify(config, client, ticket.text)
        request.state.log.update(category=prediction.category, confidence=prediction.confidence, **usage)
        return Answer(**prediction.model_dump(), request_id=request.state.id, version=config.version)

    return app
