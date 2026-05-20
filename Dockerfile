# Dockerfile
FROM ghcr.io/prefix-dev/pixi:latest

# Set working directory
WORKDIR /app

# Copy Pixi dependency files first for Docker caching
COPY pixi.toml pixi.lock* /app/

# Install the default Pixi environment
RUN pixi install --locked || pixi install

# Copy project source code
COPY . /app

# Make local Python modules importable
ENV PYTHONPATH=/app

# Default task
CMD ["pixi", "run", "kinopt-local"]