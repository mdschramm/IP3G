# syntax=docker/dockerfile:1

# Build argument to use remote base image or build locally
ARG USE_REMOTE_BASE=false
ARG BASE_IMAGE=us-east1-docker.pkg.dev/anita-hunter/mark-ip3g-repo/ip3g:base

# Base stage: dependencies (push this rarely)
FROM continuumio/miniconda3:latest AS base

# Set up environment variables for non-interactive installs and headless matplotlib
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# System packages for scientific Python stacks (optional, most are included in conda-forge)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    gfortran \
    libopenblas-dev \
    liblapack-dev \
    libjpeg-dev \
    zlib1g-dev \
    libpng-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy environment file and create conda environment
COPY environment.yml /tmp/environment.yml
ARG CONDA_ENV_NAME=dataexplr
ENV CONDA_ENV_NAME=$CONDA_ENV_NAME
ENV PATH=/opt/conda/envs/$CONDA_ENV_NAME/bin:$PATH
RUN conda env create -f /tmp/environment.yml && conda clean -afy

# Activate conda env by default in all future RUN/CMD
SHELL ["/bin/bash", "-lc"]

# Remote base stage: pull pre-built base from registry
FROM ${BASE_IMAGE} AS base-remote

# Runtime stage: add application code
FROM base${USE_REMOTE_BASE:+-remote} AS runtime

WORKDIR /app
ENV PYTHONPATH=/app

# Explorer web stack (explorer/server.py). Installed here rather than in environment.yml
# so the fast remote-base build path picks it up without rebuilding the conda base;
# placed before the code COPYs so code changes don't re-run it. The env's own
# interpreter is named explicitly: SHELL is `bash -lc`, whose login profile puts
# the conda BASE python first, so a bare `pip` installs where nothing imports it.
COPY explorer/requirements.txt /tmp/explorer-requirements.txt
RUN /opt/conda/envs/${CONDA_ENV_NAME}/bin/python -m pip install --no-cache-dir \
        -r /tmp/explorer-requirements.txt

# Copy Python code last so changes don't invalidate dependency layers
COPY *.py /app/
COPY requirements.txt /app/
COPY preprocessing/ /app/preprocessing/
COPY evaluation/ /app/evaluation/
COPY gan/ /app/gan/
COPY classifer/ /app/classifer/
COPY diffusion/ /app/diffusion/
COPY explorer/ /app/explorer/
# Pinned third-party metric implementation (Vinas et al.) used by the
# encoding-fidelity gate and the synthetic-vs-real comparison.
COPY external/ /app/external/
# Donor-level clinical tables for the covariate join (preprocessing/covariate_join.py).
# GTEx subject phenotypes carry the ONLY source of age for the GTEx half; the Xena
# TCGA-CDR table carries sex/age/stage/grade for the TCGA half. 2.4 MB combined.
# GTEX_phenotype itself stays a bind-mount — it is listed in .dockerignore and
# every run_remote* helper already mounts it at /app/GTEX_phenotype.
COPY GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt /app/
COPY Survival_SupplementalTable_S1_20171025_xena_sp /app/

# Default command; override with `docker run ... <script>`
#
# -P (PYTHONSAFEPATH) keeps the script's own directory OFF sys.path. Without it,
# `python evaluation/test_vinas_equivalence.py` puts /app/evaluation first, where the
# module evaluation/evaluation.py shadows the evaluation PACKAGE and any
# `from evaluation import <sibling>` fails. (Scripts under evaluation/gates/ or
# evaluation/diagnostics/ no longer sit next to evaluation.py, so this particular
# failure mode wouldn't repro for those — but every import in this repo is
# package-qualified and PYTHONPATH=/app resolves them all regardless, so nothing
# needs the script directory on the path.)
ENTRYPOINT ["python", "-u", "-P"]
CMD ["preprocessing/prepare_training_data.py"]
