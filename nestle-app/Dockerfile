FROM python:3.10-slim

WORKDIR /app

# System dependencies: OpenCV libs + supervisord
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    supervisor \
    && rm -rf /var/lib/apt/lists/*

# Install API dependencies
COPY api/requirements.txt /tmp/api-requirements.txt
RUN pip install --no-cache-dir -r /tmp/api-requirements.txt

# Install UI dependencies (streamlit + requests etc.)
COPY ui/requirements.txt /tmp/ui-requirements.txt
RUN pip install --no-cache-dir -r /tmp/ui-requirements.txt

# Copy API source + model weights
COPY api/ /app/api/

# Copy UI source
COPY ui/ /app/ui/

# Copy supervisord config
COPY supervisord.conf /etc/supervisor/conf.d/nestle.conf

# Create log directory
RUN mkdir -p /var/log/supervisor

# Expose Streamlit UI port (API on 8000 is internal)
EXPOSE 8501

CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/nestle.conf"]
