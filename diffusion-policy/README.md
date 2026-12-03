# 官方 Diffusion Policy 本机评测

`weights` 在下载后保存公开模型 `lerobot/diffusion_pusht` 的权重、模型配置和归一化文件。固定的是 `046fc281b07dcb97b191aaf3d48b457347f3dabe`。主权重通过 Hugging Face 镜像取得，SHA-256 为 `42bddc7d0fe1ef928d708c207a2c9bb8ab7166c2d2b28d3c6abb955e18fb7594`，与固定修订的文件清单和 ModelScope 上的 LeRobot 文件清单一致。[LeRobot 模型卡](https://huggingface.co/lerobot/diffusion_pusht) · [ModelScope 文件](https://modelscope.cn/models/lerobot/diffusion_pusht)

`results` 保存本机评测指标和代表录像。评测沿用官方推理配置，读取最近两帧，预测 16 步，执行 8 步后重新规划，每次规划使用 100 步 DDPM 去噪。[评测结果](评测结果.md)

[下载和复跑命令](../复跑.md)
