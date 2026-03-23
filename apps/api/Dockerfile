FROM python:3.11-slim

WORKDIR /app
COPY apps/api/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /app
ENV PYTHONPATH=/app:/app/apps/api:/app/packages/core:/app/packages/envs/tabular:/app/packages/algos/tabular
ENV RL_ATLAS_DATA_DIR=/data
ENV RL_ATLAS_DB_URL=sqlite:////data/atlas.db

EXPOSE 8000
CMD ["uvicorn", "apps.api.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
