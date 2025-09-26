# DiffusionDrive Docker 部署指南

## 概述

本指南介绍如何使用Docker容器部署DiffusionDrive API服务，支持GPU加速和容器间通信。

## 前置要求

### 系统要求
- Docker >= 20.10
- Docker Compose >= 2.0
- NVIDIA Docker (nvidia-docker2) - GPU支持
- NVIDIA驱动 >= 470.x

### 安装NVIDIA Docker

```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

## 快速部署

### 1. 构建镜像

```bash
cd /workspace/DiffusionDrive
docker build -t diffusiondrive:latest .
```

### 2. 使用Docker Compose启动

```bash
# 启动所有服务
docker-compose up -d

# 查看服务状态
docker-compose ps

# 查看日志
docker-compose logs -f diffusiondrive-api
```

### 3. 验证部署

```bash
# 健康检查
curl http://localhost:12002/health

# 运行测试
docker-compose exec diffusiondrive-api python3 test_real_api.py
```

## 配置说明

### Docker镜像配置

**Dockerfile特点:**
- 基于NVIDIA CUDA 11.8镜像
- 预装PyTorch GPU版本
- 包含所有API依赖
- 支持健康检查
- 暴露12002端口

### Docker Compose配置

**主要服务:**

1. **diffusiondrive-api**: 主API服务
   - GPU支持 (nvidia runtime)
   - 端口映射: 12002:12002
   - 数据卷挂载
   - 健康检查

2. **test-client**: 测试客户端 (可选)
   - 自动运行API测试
   - 依赖API服务

3. **nginx**: 反向代理 (可选)
   - 生产环境负载均衡
   - 静态文件服务

## 环境变量

### API服务环境变量

```bash
# 服务配置
HOST=0.0.0.0                    # 监听地址
PORT=12002                      # 监听端口
DEVICE=cuda                     # 计算设备 (cuda/cpu)

# GPU配置
CUDA_VISIBLE_DEVICES=0          # 可见GPU设备

# 模型配置
MODEL_CHECKPOINT=/app/ckpt/diffusiondrive_stage2.pth
```

### 客户端环境变量

```bash
API_URL=http://diffusiondrive-api:12002  # API服务地址
```

## 数据卷挂载

### 推荐挂载方式

```yaml
volumes:
  # 只读挂载数据和模型
  - ./data:/app/data:ro
  - ./ckpt:/app/ckpt:ro
  
  # 可写挂载日志
  - ./logs:/app/logs:rw
```

### 数据准备

```bash
# 确保数据目录结构正确
ls -la data/
# data/
# ├── nuscenes/          # nuScenes数据集
# └── kmeans/            # K-means聚类文件

ls -la ckpt/
# ckpt/
# └── diffusiondrive_stage2.pth  # 模型权重
```

## 网络配置

### 容器间通信

```yaml
# 自定义网络
networks:
  diffusiondrive-network:
    driver: bridge

# 服务网络配置
services:
  diffusiondrive-api:
    networks:
      - diffusiondrive-network
```

### 端口映射

```yaml
ports:
  - "12002:12002"  # API服务
  - "80:80"        # Nginx代理 (可选)
```

## 部署模式

### 1. 开发模式

```bash
# 单容器部署
docker run -d \
  --name diffusiondrive-api \
  --runtime=nvidia \
  -p 12002:12002 \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/ckpt:/app/ckpt:ro \
  -e CUDA_VISIBLE_DEVICES=0 \
  diffusiondrive:latest
```

### 2. 生产模式

```bash
# 使用Docker Compose
docker-compose -f docker-compose.yml up -d

# 或使用生产配置
docker-compose -f docker-compose.prod.yml up -d
```

### 3. 集群模式

```yaml
# docker-compose.cluster.yml
services:
  diffusiondrive-api:
    deploy:
      replicas: 3
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

## 监控和日志

### 健康检查

```bash
# 检查容器健康状态
docker-compose ps

# 手动健康检查
curl http://localhost:12002/health
```

### 日志管理

```bash
# 查看实时日志
docker-compose logs -f diffusiondrive-api

# 查看特定时间段日志
docker-compose logs --since="2h" diffusiondrive-api

# 导出日志
docker-compose logs diffusiondrive-api > api.log
```

### 资源监控

```bash
# 容器资源使用
docker stats diffusiondrive-api

# GPU使用情况
nvidia-smi

# 容器内GPU监控
docker exec diffusiondrive-api nvidia-smi
```

## 故障排除

### 常见问题

1. **GPU不可用**
   ```bash
   # 检查NVIDIA Docker
   docker run --rm --gpus all nvidia/cuda:11.8-base nvidia-smi
   
   # 检查运行时
   docker info | grep nvidia
   ```

2. **内存不足**
   ```bash
   # 增加共享内存
   docker run --shm-size=2g diffusiondrive:latest
   ```

3. **端口冲突**
   ```bash
   # 检查端口占用
   netstat -tulpn | grep 12002
   
   # 使用不同端口
   docker run -p 12003:12002 diffusiondrive:latest
   ```

### 调试命令

```bash
# 进入容器调试
docker exec -it diffusiondrive-api bash

# 查看容器配置
docker inspect diffusiondrive-api

# 重启服务
docker-compose restart diffusiondrive-api
```

## 性能优化

### 1. 镜像优化

```dockerfile
# 多阶段构建
FROM nvidia/cuda:11.8-devel-ubuntu20.04 as builder
# ... 构建阶段

FROM nvidia/cuda:11.8-runtime-ubuntu20.04
# ... 运行阶段
```

### 2. 资源限制

```yaml
services:
  diffusiondrive-api:
    deploy:
      resources:
        limits:
          memory: 8G
          cpus: '4'
        reservations:
          memory: 4G
          cpus: '2'
```

### 3. 缓存优化

```yaml
volumes:
  - model-cache:/app/.cache  # 模型缓存
  - pip-cache:/root/.cache/pip  # pip缓存
```

## 安全配置

### 1. 网络安全

```yaml
# 限制网络访问
networks:
  diffusiondrive-network:
    driver: bridge
    internal: true  # 内部网络
```

### 2. 用户权限

```dockerfile
# 创建非root用户
RUN useradd -m -u 1000 appuser
USER appuser
```

### 3. 密钥管理

```yaml
secrets:
  api_key:
    file: ./secrets/api_key.txt

services:
  diffusiondrive-api:
    secrets:
      - api_key
```

## 扩展部署

### Kubernetes部署

```yaml
# k8s-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: diffusiondrive-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: diffusiondrive-api
  template:
    metadata:
      labels:
        app: diffusiondrive-api
    spec:
      containers:
      - name: api
        image: diffusiondrive:latest
        ports:
        - containerPort: 12002
        resources:
          limits:
            nvidia.com/gpu: 1
```

### 云平台部署

```bash
# AWS ECS
aws ecs create-service --cluster diffusiondrive --service-name api

# Google Cloud Run
gcloud run deploy diffusiondrive-api --image gcr.io/project/diffusiondrive

# Azure Container Instances
az container create --resource-group rg --name diffusiondrive-api
```

这个Docker部署指南提供了完整的容器化部署方案，包括开发、生产和集群部署模式。