FROM pytorch/pytorch:2.10.0-cuda13.0-cudnn9-runtime

WORKDIR /app

# Set environment variable to avoid interactive prompts for some packages
ENV DEBIAN_FRONTEND=noninteractive

# Install system packages
RUN apt-get update && \
    apt-get install -y --no-install-recommends zsh curl git wget
    
# Use the Oh My Zsh install script with the --unattended option
# The "|| true" at the end prevents the build from failing if the script
# exits with a non-zero status code (which it sometimes does in non-interactive environments)
RUN sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended || true
# After installing zsh and Oh My Zsh
ENV SHELL=/usr/bin/zsh
# Set Zsh as the default shell for the root user (or a specific user)
RUN usermod -s $(which zsh) root

RUN wget https://github.com/quarto-dev/quarto-cli/releases/download/v1.8.27/quarto-1.8.27-linux-amd64.deb
RUN dpkg -i quarto-1.8.27-linux-amd64.deb

RUN apt-get install -y texlive-xetex texlive-fonts-recommended texlive-plain-generic fonts-lmodern texlive-luatex && \
    rm -rf /var/lib/apt/lists/

# Tell pip it's okay to modify the system environment
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Cleanup non-compatible packages, copy, and install Python dependencies
RUN pip uninstall -y \
    jupyterlab \
    notebook \
    jupyter_server \
    jupyterlab-lsp \
    jupyterlab-spreadsheet-editor \
    aquirdturtle-collapsible-headings || true
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Set up accelerate configuration
RUN accelerate config default

# For rootless Docker: Run as root inside container
# (This root is mapped to your host user in rootless mode)
RUN mkdir -p /root/.kaggle /root/.cache /kaggle && \
    chmod -R 755 /root /app /kaggle

# Generate jupyter config
RUN jupyter lab --generate-config

# Copy jupyter-lab config settings
COPY jupyter_lab_config.py /root/.jupyter/jupyter_lab_config.py

EXPOSE 8888

# Use a script as entrypoint to handle password configuration
COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh
RUN luaotfload-tool --update --force

RUN fc-cache -f -v

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
