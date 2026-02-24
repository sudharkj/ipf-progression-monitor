#!/bin/bash
set -e

# Build jupyter command
CMD="jupyter lab --notebook-dir=/app --ip=0.0.0.0 --no-browser --allow-root"

# Add password if JUPYTER_PASSWORD_HASH is set
if [ -n "$JUPYTER_PASSWORD_HASH" ]; then
    CMD="$CMD --ServerApp.password='$JUPYTER_PASSWORD_HASH' --ServerApp.token=''"
fi

# Execute the command
exec $CMD
