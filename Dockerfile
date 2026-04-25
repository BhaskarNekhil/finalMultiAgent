FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p data checkpoints/scanner checkpoints/commander checkpoints/online

EXPOSE 7860

# Default: start the server (inference mode)
# Override to train:  docker run ... python train.py --model Qwen/Qwen2.5-0.5B-Instruct
CMD ["bash", "start.sh"]
