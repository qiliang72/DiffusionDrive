# DiffusionDrive API 使用指南

## 概述

本项目将DiffusionDrive模型封装为REST API服务，支持实时自动驾驶推论。API可以接收图片数据，返回目标检测和路径规划结果。

## 环境要求

### 硬件要求
- GPU: NVIDIA GPU (推荐Tesla T4或更高)
- 内存: 至少8GB RAM
- 存储: 至少10GB可用空间

### 软件依赖
- Python 3.8+
- CUDA 11.8+
- PyTorch 2.7+
- Flask
- PIL/Pillow
- NumPy

## 快速开始

### 1. 启动API服务器

```bash
cd /workspace/DiffusionDrive
python3 nuscenes_api_server.py
```

服务器将在 `http://localhost:12002` 启动

### 2. 检查服务状态

```bash
curl http://localhost:12002/health
```

预期响应:
```json
{
    "status": "healthy",
    "model_loaded": true,
    "device": "cuda",
    "gpu_available": true,
    "gpu_count": 1
}
```

### 3. 运行测试

```bash
# 基础功能测试
python3 test_real_api.py

# 性能基准测试
python3 performance_test.py

# 完整功能演示
python3 final_demo.py
```

## API 接口详解

### 1. 健康检查
```http
GET /health
```

**响应示例:**
```json
{
    "status": "healthy",
    "model_loaded": true,
    "device": "cuda",
    "gpu_available": true,
    "gpu_count": 1,
    "timestamp": 1758809120.678
}
```

### 2. 图片推论 (Base64)
```http
POST /predict
Content-Type: application/json
```

**请求体:**
```json
{
    "images": ["base64_encoded_image_data"],
    "camera_names": ["CAM_FRONT"]  // 可选
}
```

**响应示例:**
```json
{
    "success": true,
    "results": [
        {
            "detections": [
                {
                    "class": "car",
                    "confidence": 0.487,
                    "bbox": [-0.05, -0.07, -0.04, 0.07],
                    "location": [0.02, 0.03, -0.06]
                }
            ],
            "planning": {
                "trajectory": [[0.031, -0.052], [-0.093, -0.119]],
                "command": "LANE_FOLLOW",
                "speed": 13.7
            },
            "metadata": {
                "image_index": 0,
                "model_version": "DiffusionDrive-nuScenes"
            }
        }
    ],
    "inference_time": 0.017,
    "num_images": 1
}
```

### 3. 文件上传推论
```http
POST /predict_files
Content-Type: multipart/form-data
```

**请求:**
```bash
curl -X POST -F "files=@image.jpg" http://localhost:12002/predict_files
```

## 使用示例

### Python客户端示例

```python
import requests
import base64
import json

# 1. 健康检查
response = requests.get('http://localhost:12002/health')
print(response.json())

# 2. 图片推论
with open('test_image.jpg', 'rb') as f:
    img_data = f.read()

img_base64 = base64.b64encode(img_data).decode('utf-8')

payload = {
    "images": [img_base64]
}

response = requests.post(
    'http://localhost:12002/predict',
    json=payload,
    headers={'Content-Type': 'application/json'}
)

result = response.json()
print(f"检测到 {len(result['results'][0]['detections'])} 个目标")
print(f"规划轨迹包含 {len(result['results'][0]['planning']['trajectory'])} 个路径点")
```

### 多相机推论示例

```python
import requests
import base64

# 准备多个相机图片
images_base64 = []
camera_names = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']

for i, camera in enumerate(camera_names):
    with open(f'{camera.lower()}.jpg', 'rb') as f:
        img_data = f.read()
    img_base64 = base64.b64encode(img_data).decode('utf-8')
    images_base64.append(img_base64)

# 发送多相机推论请求
payload = {
    "images": images_base64,
    "camera_names": camera_names
}

response = requests.post('http://localhost:12002/predict', json=payload)
result = response.json()

print(f"处理了 {len(result['results'])} 个相机的图片")
for i, camera in enumerate(camera_names):
    detections = len(result['results'][i]['detections'])
    print(f"{camera}: {detections} 个检测结果")
```

### JavaScript客户端示例

```javascript
// 健康检查
fetch('http://localhost:12002/health')
    .then(response => response.json())
    .then(data => console.log('API状态:', data.status));

// 图片推论
async function predictImage(imageFile) {
    const formData = new FormData();
    formData.append('files', imageFile);
    
    const response = await fetch('http://localhost:12002/predict_files', {
        method: 'POST',
        body: formData
    });
    
    const result = await response.json();
    console.log('推论结果:', result);
    return result;
}
```

## 容器间通信

### Docker网络配置

```yaml
# docker-compose.yml
version: '3.8'
services:
  diffusiondrive-api:
    build: .
    ports:
      - "12002:12002"
    environment:
      - CUDA_VISIBLE_DEVICES=0
    runtime: nvidia
    
  client-app:
    build: ./client
    depends_on:
      - diffusiondrive-api
    environment:
      - API_URL=http://diffusiondrive-api:12002
```

### 容器内调用示例

```python
import os
import requests

# 从环境变量获取API地址
API_URL = os.getenv('API_URL', 'http://localhost:12002')

def call_api(image_data):
    response = requests.post(
        f'{API_URL}/predict',
        json={'images': [image_data]},
        timeout=30
    )
    return response.json()
```

## 性能优化建议

### 1. 批处理优化
- 单次请求处理多张图片可以提高吞吐量
- 建议批大小: 2-6张图片

### 2. 网络优化
- 使用图片压缩减少传输时间
- 考虑使用WebSocket进行实时通信

### 3. 内存管理
- 定期清理GPU内存
- 监控内存使用情况

## 故障排除

### 常见问题

1. **GPU内存不足**
   ```
   解决方案: 减少批大小或使用CPU模式
   ```

2. **模型加载失败**
   ```
   检查: 模型文件是否存在于 ckpt/ 目录
   ```

3. **API响应超时**
   ```
   调整: 增加客户端超时时间
   ```

### 日志查看

```bash
# 查看API服务器日志
python3 nuscenes_api_server.py 2>&1 | tee api.log
```

## 监控和维护

### 性能监控

```python
import psutil
import GPUtil

# CPU和内存监控
cpu_percent = psutil.cpu_percent()
memory_percent = psutil.virtual_memory().percent

# GPU监控
gpus = GPUtil.getGPUs()
for gpu in gpus:
    print(f"GPU {gpu.id}: {gpu.memoryUtil*100:.1f}% 内存使用")
```

### 健康检查脚本

```bash
#!/bin/bash
# health_check.sh

API_URL="http://localhost:12002"
RESPONSE=$(curl -s -o /dev/null -w "%{http_code}" $API_URL/health)

if [ $RESPONSE -eq 200 ]; then
    echo "API服务正常"
    exit 0
else
    echo "API服务异常: HTTP $RESPONSE"
    exit 1
fi
```

## 扩展开发

### 自定义推论逻辑

```python
class CustomInferenceEngine(NuScenesInferenceEngine):
    def postprocess_results(self, model_outputs, num_images):
        # 自定义后处理逻辑
        results = super().postprocess_results(model_outputs, num_images)
        
        # 添加自定义字段
        for result in results:
            result['custom_field'] = 'custom_value'
        
        return results
```

### 添加新的API端点

```python
@app.route('/custom_predict', methods=['POST'])
def custom_predict():
    # 自定义推论端点
    pass
```

这个使用指南提供了完整的API使用说明，包括接口详解、代码示例、容器部署和故障排除等内容。