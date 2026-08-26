FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/

# Train at build time so the image is self-contained. For real workloads,
# mount /srv/artifacts and drop this line — never bake production models
# into images you rebuild for code changes.
RUN python -m app.train

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
