#!/bin/bash
# DiffusionDrive API 服务器启动脚本

set -e

echo "🚗 DiffusionDrive API 服务器启动脚本"
echo "=================================="

# 检查Python环境
echo "📋 检查Python环境..."
python3 --version
pip3 --version

# 检查CUDA环境
echo "🎮 检查CUDA环境..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
else
    echo "⚠️  NVIDIA GPU未检测到，将使用CPU模式"
fi

# 检查依赖
echo "📦 检查依赖..."
python3 -c "
import torch
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU数量: {torch.cuda.device_count()}')
    print(f'当前GPU: {torch.cuda.get_device_name(0)}')
"

# 检查数据和模型文件
echo "📂 检查数据和模型文件..."
if [ -d "data/nuscenes" ]; then
    echo "✅ nuScenes数据目录存在"
    echo "   样本数量: $(find data/nuscenes/samples -name "*.jpg" | wc -l)"
else
    echo "❌ nuScenes数据目录不存在"
fi

if [ -f "ckpt/diffusiondrive_stage2.pth" ]; then
    echo "✅ 模型权重文件存在"
    echo "   文件大小: $(du -h ckpt/diffusiondrive_stage2.pth | cut -f1)"
else
    echo "❌ 模型权重文件不存在"
fi

if [ -d "data/kmeans" ]; then
    echo "✅ K-means文件目录存在"
    echo "   文件数量: $(ls data/kmeans/*.npy | wc -l)"
else
    echo "❌ K-means文件目录不存在"
fi

# 设置环境变量
export HOST=${HOST:-"0.0.0.0"}
export PORT=${PORT:-"12002"}
export DEVICE=${DEVICE:-"cuda"}

echo ""
echo "🚀 启动API服务器..."
echo "   地址: http://$HOST:$PORT"
echo "   设备: $DEVICE"
echo ""

# 启动服务器
python3 nuscenes_api_server.py