FROM python:3.12-slim

WORKDIR /app

# Copy requirements before application code so dependency layers are cached.
COPY requirements.txt .
RUN python -m pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

COPY app ./app
COPY src ./src
COPY data/restaurants.csv ./data/restaurants.csv
COPY models ./models
COPY prompts ./prompts
COPY scripts ./scripts
COPY README.md .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
