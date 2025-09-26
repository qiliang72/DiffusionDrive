# DiffusionDrive API 使用说明

## 文件说明

### 核心文件
- `nuscenes_api_server.py` - 主要的API服务器，支持GPU推论
- `test_real_api.py` - 使用真实nuScenes数据的API测试脚本
- `performance_test.py` - 性能测试脚本
- `final_demo.py` - 完整功能演示脚本

### 数据和模型
- `data/nuscenes/` - nuScenes mini数据集 (3.88GB)
- `data/kmeans/` - K-means聚类文件
- `ckpt/diffusiondrive_stage2.pth` - 预训练模型权重 (1.1GB)

## 快速启动

### 1. 启动API服务器
```bash
cd /workspace/DiffusionDrive
python3 nuscenes_api_server.py
```

### 2. 测试API功能
```bash
# 基础功能测试
python3 test_real_api.py

# 性能测试
python3 performance_test.py

# 完整演示
python3 final_demo.py
```

## API端点

- `GET /` - API信息
- `GET /health` - 健康检查
- `POST /predict` - 图片推论 (Base64格式)
- `POST /predict_files` - 文件上传推论

## 性能指标

- **单图片推论**: ~45 FPS
- **多相机推论**: ~58 FPS  
- **GPU**: Tesla T4
- **实时性**: 满足自动驾驶要求 (>30 FPS)

## 容器部署

API服务器设计为可在Docker容器中运行，支持容器间通信。