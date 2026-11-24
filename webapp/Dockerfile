FROM python:3.11-slim
WORKDIR /app
COPY requirements-web.txt /app/
RUN pip install --no-cache-dir -r requirements-web.txt
COPY . /app/
EXPOSE 8000
CMD ["uvicorn", "webapp.app:app", "--host", "0.0.0.0", "--port", "8000"]