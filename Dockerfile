FROM python:3.12.8-slim
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY . .
# docker build -t mm . && docker run --rm mm            (end-to-end demo, <3 min)
# docker run --rm mm python -m pytest -q                 (tests)
CMD ["python", "-m", "mm.demo", "--seeds", "10", "--steps", "6000"]
