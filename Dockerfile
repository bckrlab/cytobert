FROM mambaorg/micromamba:2.8-cuda12.2.2-ubuntu22.04

# required for setuptools_scm since we don't copy git
ENV SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0

EXPOSE 8888

# set workdir
WORKDIR /workspaces/cytobert

# Bake current repo into workspace
COPY --chown=$MAMBA_USER:$MAMBA_USER . /workspaces/cytobert

# install dependencies
RUN micromamba env create -y -n cytobert -f environment.cytobert.yml && \
    micromamba clean --all --yes

# Install project
RUN micromamba run -n cytobert pip install --no-deps -e .

# Install jupyter lab
RUN micromamba run -n cytobert pip install jupyterlab

CMD ["micromamba", "run", "-n", "cytobert", "jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--notebook-dir=notebooks"]
