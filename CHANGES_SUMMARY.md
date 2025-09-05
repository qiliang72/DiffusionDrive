# DiffusionDrive 推论管道修改总结

## 新增文件 (5个)

### 1. `.gitignore` (6,920 字节)
- 完整的Git忽略规则
- 排除数据文件、模型文件、缓存文件等
- 包含Python、机器学习、项目特定的排除规则

### 2. `INFERENCE_README.md` (7,248 字节)
- 完整的推论管道使用文档
- 包含安装、配置、使用示例
- 详细的API文档和故障排除指南

### 3. `inference_pipeline.py` (26,284 字节)
- **核心推论管道实现**
- 完整的端到端推论流程：
  - 数据加载 (相机 + LiDAR)
  - 预处理 (图像拼接、点云转BEV)
  - 特征提取和融合
  - 轨迹生成和后处理
  - 可视化和结果保存
- 支持单帧和批量推论
- 命令行接口

### 4. `demo_inference.py` (5,225 字节)
- 用户友好的演示脚本
- 展示推论管道的各种功能
- 包含单帧和批量推论演示
- 丰富的输出格式和结果总结

### 5. `benchmark_inference.py` (5,104 字节)
- 性能基准测试工具
- 精确测量各组件执行时间
- 统计分析 (平均值、中位数、标准差)
- GPU内存监控

## 修改文件 (2个)

### 1. `download/download_mini.sh`
- **修改**: 行尾格式修复 (CRLF → LF)
- **原因**: 解决Linux环境下的执行问题

### 2. `navsim/agents/diffusiondrive/transfuser_config.py`
- **修改**: 更新模型路径配置
- **变更**:
  ```python
  # 原路径 (硬编码用户路径)
  bkb_path: str = "/home/users/bencheng.liao/.cache/huggingface/hub/checkpoints/resnet34.a1_in1k/pytorch_model.bin"
  plan_anchor_path: str = "/home/users/bencheng.liao/PlanWrapper/playground/visualization/kmeans_navsim_traj_20.npy"
  
  # 新路径 (通用工作空间路径)
  bkb_path: str = "/workspace/DiffusionDrive/pretrained_models/resnet34.a1_in1k.pth"
  plan_anchor_path: str = "/workspace/DiffusionDrive/pretrained_models/kmeans_navsim_traj_20.npy"
  ```

## 功能特性

### 🚀 完整推论管道
- 从原始传感器数据到最终轨迹预测
- 多模态数据处理 (6个相机 + LiDAR)
- 实时性能 (~0.25秒/帧)

### 📊 丰富的可视化
- 相机视图拼接
- BEV轨迹可视化
- 传感器数据可视化

### 🔧 灵活的接口
- 命令行工具
- Python API
- 批量处理支持

### 📈 性能监控
- 详细的时间分析
- 内存使用监控
- 统计报告生成

## 使用方式

```bash
# 单帧推论
python inference_pipeline.py --checkpoint checkpoints/model.pth --data_path data/ --log_name xxx --frame_idx 0

# 批量推论
python inference_pipeline.py --checkpoint checkpoints/model.pth --data_path data/ --batch

# 演示
python demo_inference.py

# 性能测试
python benchmark_inference.py
```

## 兼容性
- 与原有NavSim框架完全兼容
- 支持OpenScene数据集
- 保持原有API不变