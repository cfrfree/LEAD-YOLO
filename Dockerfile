# 1. 使用开发版 PyTorch 镜像 (CUDA 12.1 + nvcc)，确保支持 NumPy 2.0
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# 2. 安装系统基础工具 (不安装 libgdal-dev，交给 conda 处理版本)
RUN apt-get update && apt-get install -y \
    build-essential \
    wget \
    git \
    vim \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PROJ_LIB=/opt/conda/share/proj

WORKDIR /workspace

# 3. 核心步骤：配置快速解算器并安装 NumPy 2.x + GDAL 3.9
# 只有 conda-forge 能直接提供精准的 GDAL 3.9 及其依赖
RUN conda install -n base conda-libmamba-solver -y && \
    conda config --set solver libmamba && \
    conda install -y -c conda-forge \
    "numpy>=2.0.0" \
    "gdal>=3.9.0" \
    "poppler>=24.0.0"

# 4. 再次确认 PyTorch 与 NumPy 2.0 的链接
# 虽然镜像自带，但重新安装一次确保其二进制库与当前的 NumPy 2.0 对齐
RUN pip install --no-cache-dir --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 5. 安装 YOLOv5 / LEAD-YOLO 项目依赖
# 现代版本的这些库大多已兼容 NumPy 2.0
RUN pip install --no-cache-dir \
    gitpython \
    ipython \
    matplotlib>=3.9.0 \
    opencv-python \
    Pillow \
    psutil \
    PyYAML>=6.0 \
    scipy>=1.13.0 \
    thop \
    einops \
    tqdm \
    tensorboard \
    pandas>=2.2.0 \
    seaborn \
    pycocotools \
    timm \
    requests \
    setuptools \
    wheel

CMD ["/bin/bash"]