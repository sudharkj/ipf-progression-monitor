#!/bin/zsh

set -e

echo "=== Starting IPF Jupyter Lab (Rootless Docker) ==="
echo ""

# Ensure DOCKER_HOST is set for rootless
export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock

# Verify password hash is set
if [ -z "$JUPYTER_PASSWORD_HASH" ]; then
    echo "❌ Error: JUPYTER_PASSWORD_HASH not set in .env"
    exit 1
fi

# Stop existing container
docker stop ipf-jupyter 2>/dev/null && echo "Stopped existing container" || true

# Start container
echo "Starting Jupyter Lab with password authentication..."
nohup docker run --rm \
  --name ipf-jupyter \
  --gpus all \
  -p 8888:8888 \
  -e JUPYTER_PASSWORD_HASH="$JUPYTER_PASSWORD_HASH" \
  -v ~/workspace/ipf-progression-monitor/:/app \
  -v ~/data/osic-pulmonary-fibrosis-progression:/app/data \
  -v ~/jupyter-settings:/root/.jupyter/lab/user-settings \
  -v ~/kaggle/.kaggle:/root/.kaggle:ro \
  -v ~/kaggle/.cache:/root/.cache \
  -v ~/.gitconfig:/root/.gitconfig \
  --env-file ~/.tokens \
  ipf > ~/.logs/ipf.out 2>&1 &

echo ""
echo "✓ Jupyter Lab started!"
echo ""
echo "Access at: http://localhost:8888"
echo "Use your password (not token) to log in"
echo ""
echo "Commands:"
echo "  View logs:  tail -f .logs/ipf.out"
echo "  Stop:       docker stop ipf-jupyter"
