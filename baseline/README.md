# Lift 与 PushT 原版及第二版复测

[实验结果](实验结果.md) 包含 2 个 Lift 权重、2 个 PushT 原版权重和 3 组改进方案的逐回合对照。[早期实验报告](早期实验报告.md) 说明输入、推理和训练改动。

`project/act_sim` 来自第一版项目。原版 PushT 两组结果来自 36,000 和 46,000 步检查点。Lift 来自 4,000 和 7,000 步检查点。

小组第二版重训使用 [4,000 步训练配方](pusht-act-4000/recipe.json)。运行时需将原实验的 `pusht_improve.py` 放在 [run_cached_training.py](project/run_cached_training.py) 同级目录。这个包装脚本会将视频帧读入缓存，并抽查解码结果。

```powershell
python baseline/project/run_cached_training.py train-act --splits baseline/project/data/pusht-split --steps 4000 --batch-size 32 --workers 0 --val-episodes 20 --test-episodes 10 --output runs/act-4000
```

[数据准备与其他实验命令](../复跑.md)
