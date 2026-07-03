# Use tensorflow/tensorflow as Trainer Image to train the model 
FROM tensorflow/tensorflow:2.15.0 AS trainer

# Set working directory
WORKDIR /build

# Copy requirements and install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy dataset and training script into container
COPY dataset.csv train.py ./

# Train the model
RUN python train.py


# Use slim variant for smaller final image
FROM tensorflow/tensorflow:2.15.0

# Set working directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

# Copy application files with proper ownership
COPY --chown=appuser:appuser templates/ ./templates/
COPY --chown=appuser:appuser main.py ./
COPY --chown=appuser:appuser --from=trainer /build/joke/ ./joke/
COPY --chown=appuser:appuser --from=trainer /build/tokenizer.pickle ./

# Switch to non-root user
USER appuser

# Expose Application on port 8080
EXPOSE 8080

# Add health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/ || exit 1

# Run the application
ENTRYPOINT ["python", "main.py"]
