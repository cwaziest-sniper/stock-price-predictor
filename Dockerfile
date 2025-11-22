
# Stage 1 — Build Wheels

FROM python:3.12-slim AS builder

WORKDIR /app

# Install build tools only for this stage
RUN apt-get update && apt-get install -y build-essential

# Copy requirements and build wheels
COPY requirements.txt .
RUN pip wheel --wheel-dir /wheels -r requirements.txt



# Stage 2 — Final Image

FROM python:3.12-slim

WORKDIR /app

# Install wheels produced in the builder stage
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*

# Copy application code
COPY . .

EXPOSE 8501

ENTRYPOINT ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
