# DiffusionDrive API Docker配置
FROM nvidia/cuda:11.8-devel-ubuntu20.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    wget \
    curl \
    git \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制依赖文件
COPY requirements_api.txt .

# 安装Python依赖
RUN pip3 install --no-cache-dir -r requirements_api.txt

# 安装PyTorch (CUDA版本)
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 复制应用代码
COPY nuscenes_api_server.py .
COPY test_real_api.py .
COPY performance_test.py .
COPY final_demo.py .

# 创建数据和模型目录
RUN mkdir -p /app/data/nuscenes /app/data/kmeans /app/ckpt

# 设置权限
RUN chmod +x *.py

# 暴露端口
EXPOSE 12002

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:12002/health || exit 1

# 启动命令
CMD ["python3", "nuscenes_api_server.py"]