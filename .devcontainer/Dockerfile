FROM mcr.microsoft.com/devcontainers/miniconda:1-3

ARG CONDA_OVERRIDE_CUDA="12.2"

RUN apt-get update && \
    apt-get install -y tmux && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY environment.cytofm.yml environment.thesis.yml /tmp/conda-tmp/

RUN /opt/conda/bin/conda env create -f /tmp/conda-tmp/environment.thesis.yml
RUN /opt/conda/bin/conda env create -f /tmp/conda-tmp/environment.cytofm.yml


RUN rm -rf /tmp/conda-tmp

# Install CUDA Toolkit 12.1 into cytofm
RUN /opt/conda/bin/conda run -n cytofm conda install -c nvidia/label/cuda-12.1.0 cuda-toolkit -y


# Install Transformers, Datasets, Accelerate
RUN /opt/conda/bin/conda run -n cytofm pip install transformers==4.36.2 datasets accelerate

# 
RUN /opt/conda/bin/conda run -n cytofm pip install transformers==4.36.2 datasets accelerate

#
RUN /opt/conda/bin/conda clean -a -y

