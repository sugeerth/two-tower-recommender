# Two-tower recommender REST API.
# Build:  docker build -t two-tower .
# Run:    docker run -p 8000:8000 two-tower      -> http://localhost:8000/docs
# Your own model: mount it and set MODEL_DIR, e.g.
#         docker run -p 8000:8000 -v $PWD/models/mine:/model -e MODEL_DIR=/model two-tower
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY two_tower ./two_tower
RUN pip install ".[serve]"

# Bake in the job-matching example model so the image works out of the box.
COPY examples ./examples
RUN python examples/job_matching/run.py > /dev/null

ENV MODEL_DIR=/app/examples/job_matching/model PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn --factory two_tower.server:app_from_env --host 0.0.0.0 --port ${PORT}"]
