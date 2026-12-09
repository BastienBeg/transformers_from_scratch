# Build depuis la racine du dépôt :
#   docker build -f webapp/Dockerfile -t arithmetic-transformer .
#   docker run -p 8000:8000 arithmetic-transformer
FROM python:3.11-slim
WORKDIR /app
COPY webapp/requirements-web.txt /app/webapp/
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r webapp/requirements-web.txt
COPY src/ /app/src/
COPY webapp/ /app/webapp/
COPY models/runs/ /app/models/runs/
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
EXPOSE 8000
CMD ["uvicorn", "webapp.app:app", "--host", "0.0.0.0", "--port", "8000"]
