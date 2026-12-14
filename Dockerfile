# CUDA image with the extension prebuilt for Volta, Ampere and Ada/Hopper GPUs.
# Build: docker build -t gs-from-scratch .
# Run:   docker run --gpus all -v $PWD/data:/app/data gs-from-scratch gs train data/360_v2/garden
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04

# No GPU is needed to build: the target architectures are fixed, and MAX_JOBS bounds nvcc's
# memory use on small build machines.
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="7.0;8.0;8.6;8.9;9.0" MAX_JOBS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git ninja-build && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Ubuntu 22.04 ships setuptools 59, which predates PEP 621 ([project] in pyproject.toml);
# --no-build-isolation below uses whatever is installed, so upgrade it first.
RUN pip3 install --upgrade pip "setuptools>=68" wheel ninja
RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
COPY pyproject.toml setup.py README.md ./
COPY gs ./gs
RUN pip3 install --no-build-isolation ".[eval,dev]"
COPY tests ./tests
COPY scripts ./scripts
CMD ["gs", "--help"]
