FROM python:3.13-slim
# Install requirement
WORKDIR /app
RUN python3 -m venv /.venv
ENV PATH="/.venv/bin:$PATH"
COPY ./requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir -r requirements.txt
# Copy all files and run
COPY . /app/
CMD [ "opentelemetry-instrument", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1" ]
EXPOSE 8000
