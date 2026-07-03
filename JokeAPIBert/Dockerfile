# Use specific model image version
FROM lukeroy/dbe-models:latest as data

# Use specific TensorFlow version
FROM tensorflow/tensorflow:2.15.0

# Set working directory
WORKDIR /app

# Install dependencies with no cache to reduce image size
RUN pip install --no-cache-dir \
    openpyxl \
    numpy \
    pandas \
    matplotlib \
    tensorflow-text \
    flask \
    Jinja2 \
    waitress \
    pyjokes && \
    apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Create model directory and copy model
RUN mkdir -p model
COPY --from=data /models/model_small_bert_bert_en_uncased_L-2_H-128_A-2_20221121-234352 /model/

# Download answers.json
RUN curl -o answers.json https://raw.githubusercontent.com/skywalkeretw/DBE-Humor-Prototype/master/Datasets/answers.json

# Create non-root user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

# Copy application files with proper ownership
COPY --chown=appuser:appuser templates/ ./templates/
COPY --chown=appuser:appuser static/ ./static/
COPY --chown=appuser:appuser main.py ./

# Switch to non-root user
USER appuser

# Set environment variables
ENV CUDA_VISIBLE_DEVICES=''
ENV TF_CPP_MIN_LOG_LEVEL='3'

# Expose application on port 8080
EXPOSE 8080

# Add health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/ || exit 1

# Run the application
ENTRYPOINT ["python", "main.py"]
