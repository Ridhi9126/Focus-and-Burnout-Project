FROM python:3.11-slim

# Node for the Express gateway (Debian's nodejs is >=18, which has built-in fetch)
RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY backend/package*.json backend/
RUN cd backend && npm ci --omit=dev

COPY . .

# Train at build time so the image always contains a model made with these library versions
RUN cd ml && python generate_data.py && python train.py

ENV ML_URL=http://127.0.0.1:8000
EXPOSE 3000
CMD ["sh", "start.sh"]
