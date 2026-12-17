FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "numpy<2" pybind11 setuptools wheel scikit-learn pandas tqdm h5py
COPY nncodec /nncodec
WORKDIR /nncodec
RUN python setup.py build_ext --inplace
