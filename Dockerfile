FROM python:3.12-slim

WORKDIR /srv
# Без MLflow и pytest: сервису они не нужны
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ app/
COPY configs/ configs/
COPY prompts/ prompts/

RUN useradd service
USER service

EXPOSE 8000
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
