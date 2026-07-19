# 训练
## 云端训练常用的命令行
### conda 环境
`conda env list`
`conda create -n robotics python=3.10 -y`
`conda activate rl_gpu`
`conda init`
`source activate robotics`

### 验证pytorch和cuda版本是否匹配：
`python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); import numpy; print(f'numpy: {numpy.__version__}')"`

### 安装依赖
`pip install -r requirements.txt`

### 运行train代码
`python -m scripts.ppo_train`

## tensorboard
`tensorboard --logdir .\s\`