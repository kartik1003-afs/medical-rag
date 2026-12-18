# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Install uv from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory in the container
WORKDIR /app

# Copy the project files
COPY . .

# Sync the project dependencies using uv
RUN uv sync --no-dev || uv sync

# Expose Backend (8000) and Streamlit Frontend (8501)
EXPOSE 8000 8501

# Launch FastAPI backend and Streamlit frontend together
CMD ["sh", "-c", "uv run uvicorn backend.server:app --host 0.0.0.0 --port 8000 & uv run streamlit run frontend/app.py --server.port=8501 --server.address=0.0.0.0"]
