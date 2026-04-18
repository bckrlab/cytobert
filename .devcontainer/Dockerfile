FROM mcr.microsoft.com/devcontainers/miniconda:1-3

ARG CONDA_OVERRIDE_CUDA="12.2"

RUN apt-get update && \
    apt-get install -y tmux && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY environment.scgpt.yml environment.thesis.yml /tmp/conda-tmp/

RUN /opt/conda/bin/conda env create -f /tmp/conda-tmp/environment.thesis.yml
RUN /opt/conda/bin/conda env create -f /tmp/conda-tmp/environment.scgpt.yml


RUN rm -rf /tmp/conda-tmp

# Install CUDA Toolkit 12.1 into scgpt
RUN /opt/conda/bin/conda run -n scgpt conda install -c nvidia/label/cuda-12.1.0 cuda-toolkit -y

# Install FlashAttention
RUN /opt/conda/bin/conda run -n scgpt pip install flash-attn==1.0.4 --no-build-isolation

# Install FAISS GPU (conda-forge or pytorch channel as needed)
RUN /opt/conda/bin/conda run -n scgpt conda install -c conda-forge faiss-gpu -y

# Install Transformers, Datasets, Accelerate
RUN /opt/conda/bin/conda run -n scgpt pip install transformers==4.36.2 datasets accelerate

# Install Transformers, Datasets, Accelerate
RUN /opt/conda/bin/conda run -n scgpt conda install -y zlib

# # Install pycytodata from kevin931 channel
# RUN /opt/conda/bin/conda run -n scgpt conda install pycytodata -c kevin931 -c bioconda

# # ------------------------------------------------------------------
# # NEW: install Bioconductor + HDCytoData
# # ------------------------------------------------------------------
# COPY install_bioc.R /tmp/install_bioc.R
# RUN /opt/conda/bin/conda run -n scgpt Rscript /tmp/install_bioc.R && \
#     rm /tmp/install_bioc.R

# OPTIONAL: clean up conda packages to reduce image size
RUN /opt/conda/bin/conda clean -a -y

