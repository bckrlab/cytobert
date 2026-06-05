FROM mcr.microsoft.com/devcontainers/miniconda:1-3

ARG CONDA_OVERRIDE_CUDA="12.2"

RUN apt-get update && \
    apt-get install -y tmux && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY environment.cytofm.yml /tmp/conda-tmp/

RUN /opt/conda/bin/conda env create -f /tmp/conda-tmp/environment.cytofm.yml

RUN rm -rf /tmp/conda-tmp

RUN /opt/conda/bin/conda clean -a -y

