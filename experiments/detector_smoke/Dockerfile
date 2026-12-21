FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TORCH_CUDA_ARCH_LIST=8.6
ENV MAX_JOBS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    git \
    python3.8 \
    python3.8-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN python3.8 -m pip install --no-cache-dir pip==24.3.1

COPY requirements.txt /tmp/detector-smoke-requirements.txt
RUN python3.8 -m pip install --no-cache-dir numpy==1.23.5 \
    && python3.8 -m pip install --no-cache-dir --no-build-isolation \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    -r /tmp/detector-smoke-requirements.txt

RUN git clone --depth 1 --branch v0.5.2 \
    https://github.com/open-mmlab/OpenPCDet.git /opt/OpenPCDet \
    && test "$(git -C /opt/OpenPCDet rev-parse HEAD)" = \
       "b6fbf07fa0d6ca391037d02855a6e704f5478731"

WORKDIR /opt/OpenPCDet
RUN python3.8 setup.py develop

ENV PYTHONPATH=/opt/OpenPCDet
WORKDIR /opt/OpenPCDet/tools
