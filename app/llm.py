"""Клиент локального сервера vLLM."""

import httpx


class LLMError(Exception):
    """Модель недоступна или ответила ошибкой."""


class LLMTimeout(LLMError):
    """Модель не ответила вовремя."""


class InvalidModelOutput(LLMError):
    """Ответ модели не подходит под схему."""


class VLLMClient:
    def __init__(self, base_url, timeout=30, transport=None):
        # Без trust_env=False запросы к localhost могут уйти в системный прокси
        self.http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport, trust_env=False)

    def chat(self, config, messages, schema) -> tuple[str, dict]:
        """Вернуть текст ответа и расход токенов."""
        try:
            response = self.http.post("/v1/chat/completions", json={
                "model": config.model,
                "messages": messages,
                "temperature": config.temperature,
                "seed": config.seed,
                "max_tokens": config.max_tokens,
                "response_format": {"type": "json_schema", "json_schema": {"name": "ticket", "schema": schema}},
                # Qwen3 по умолчанию рассуждает перед ответом и может не уложиться в max_tokens
                "chat_template_kwargs": {"enable_thinking": False},
            })
            response.raise_for_status()
        except httpx.TimeoutException as e:
            raise LLMTimeout(str(e)) from e
        except httpx.HTTPError as e:
            raise LLMError(str(e)) from e
        data = response.json()
        usage = {key: data["usage"][key] for key in ("prompt_tokens", "completion_tokens")}
        return data["choices"][0]["message"]["content"], usage

    def check_model(self, config) -> str:
        """Убедиться, что по этому адресу запущена нужная модель. Возвращает версию vLLM."""
        try:
            response = self.http.get("/v1/models")
            response.raise_for_status()
            vllm_version = self.http.get("/version").json()["version"]
        except httpx.HTTPError as e:
            raise LLMError(f"{config.llm_url} не отвечает: {e}") from e
        served = [m["id"] for m in response.json()["data"]]
        if config.model not in served:
            raise LLMError(f"На {config.llm_url} запущена {served}, а нужна {config.model}")
        return vllm_version


class FakeClient:
    """Постоянный ответ вместо модели: для тестов и запуска без GPU."""

    def chat(self, config, messages, schema) -> tuple[str, dict]:
        answer = '{"category": "other", "confidence": 0.5, "reason": "Ответ заглушки"}'
        return answer, {"prompt_tokens": 0, "completion_tokens": 0}
