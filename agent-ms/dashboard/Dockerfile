FROM python:3.13-slim
WORKDIR /app
RUN python3 -m venv /.venv
ENV PATH="/.venv/bin:$PATH"
COPY ./dashboard/requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir -r requirements.txt
COPY ./dashboard/app.py /app/app.py
# --server.headless: no browser-launch attempt / no usage-stats prompt inside
# a container. --server.address 0.0.0.0: bind all interfaces, not just
# localhost, so traffic from the Service reaches it.
CMD [ "streamlit", "run", "app.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true" ]
EXPOSE 8501
