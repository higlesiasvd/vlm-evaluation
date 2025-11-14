FROM python:3.10-slim

WORKDIR /app

# Instalar dependencias del sistema
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copiar requirements
COPY requirements.txt .

# Instalar dependencias Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código y dataset
COPY evaluate_vlms.py .
COPY dataset ./dataset

# Crear directorio de resultados
RUN mkdir -p results

CMD ["python", "evaluate_vlms.py"]