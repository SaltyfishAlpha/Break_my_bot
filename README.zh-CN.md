# Break My Bot

[English](README.md) | **简体中文**

**一只能察觉“世界不再按预期运转”的仿真宇树 Go2 四足机器狗。**

一个学出来的世界模型以 50 Hz 监视运动策略，做三件事：
- 通过校准过的惊讶度（surprisal）发现物理变化，例如脚下结冰或被推一把；
- 提前约 1 秒预测摔倒；
- 想象机器人接下来会走到哪里。

整套系统在 Isaac Lab 中训练，并在第二个物理引擎 Unity 中重新验证。在 Unity 里，玩家可以实时搭建障碍、干扰机器人；
LLM 飞行员（Claude）可以驾驶它，既可以通过 MCP 工具，也可以在游戏内直接调用 API，世界模型充当它的安全层。

**[▶ 演示视频（40 秒，1080p）](https://github.com/longwindwang1/Break_my_bot/raw/main/docs/media/demo.mp4)**：一次推搡和一块冰面触发世界模型警报，随后 Claude 驾驶机器人走到目标点。

> 状态（2026-12-13）：Isaac Lab 与 Unity 两侧均已搭建并评估完毕，剩下的是报告。所有内容都在仿真中运行，没有真机部署。

## 流程

```mermaid
flowchart LR
  subgraph train["Isaac Lab + PyTorch：训练"]
    T["教师 PPO<br/>特权观测"] -->|DAgger 蒸馏| S["学生策略<br/>观测 + 0.5 秒历史"]
    S --> D["采集：常规、<br/>随机化、事件"]
    D --> WM["世界模型<br/>5 个高斯 MLP"]
    D --> TR["地形风险 CNN"]
  end
  subgraph play["Unity：游玩"]
    P["50 Hz 策略"] --> M["世界模型监视器<br/>surprisal + CUSUM"]
    M --> H["HUD、幽灵预览、<br/>谨慎步态"]
    G["玩家：推、冰、<br/>坑、障碍"] --> P
    C["前置摄像头"] --> R["RGB 冰面网络"] --> TRU["地形风险<br/>（减速）"] --> P
    L["Claude 飞行员<br/>MCP 或游戏内 API"] -->|"指令，由世界模型检查"| P
  end
  train -->|"ONNX + 一致性测试"| play
```

## 组成
1. **鲁棒运动策略**（`isaac/bmb_tasks/`）。
   - 教师用 PPO 在 4096 个并行环境中训练，能看到特权状态：脚部摩擦、载荷、质心偏移、电机增益和接触力。
   - 训练包含降到 μ 0.05 的摩擦课程、回合中途摩擦变化、推搡，以及在欺骗性高度扫描下的坑。
   - 可部署的学生策略用 DAgger 方式蒸馏而来，只看机器人真正拥有的信息：标准观测加 0.5 秒本体感觉历史（1360 维），
     并由此隐式推断摩擦。
2. **世界模型**（`models/world_model/`）。
   - 5 个高斯 MLP 的集成（3 × 512，共 430 万参数）。
   - 输入：6 帧历史、动作和高度扫描。
   - 输出：下一状态变化量及其方差、基座位移，以及 0.2 / 0.5 / 1 秒内摔倒的概率。
   - 损失：单步 NLL，加 5 步开环展开损失，加摔倒的 BCE。动力学部分只见过正常物理，所以冰和推搡仍然“令人惊讶”；
     摔倒预测头则在完整随机化数据上重新拟合。
3. **惊讶检测**（`models/world_model/surprisal.py`）。标准化残差输入两个检测器：针对冲击的尖峰检测器，和针对持续变化的
   CUSUM。阈值由“干净行走每 10 分钟 1 次误报”的预算确定：在一半干净数据上设定，在另一半上检验。
4. **地形风险模型**（`models/terrain_risk/`）。全卷积 CNN（约 3 万参数），把射线投射的高度网格加上“可见冰面”标记映射
   为每个格子的摔倒概率。自我中心窗口给出前方风险图，整张关卡给出危险图。
5. **RGB 可见冰面模型**（`models/rgb_ice/`）。作用在 Go2 前置摄像头（320 × 180）上的 4.2 万参数分割网络（TinySeg），
   可以替代特权的“可见冰面”标记。它在 Unity 程序化生成的多样场景（光照、纹理、困难负样本）上训练了三轮，
   每一轮都有预先登记的判定规则。
6. **Isaac Lab → Unity**（`unity/`）。
   - 观测构造、直流电机执行器模型、高度扫描器和坐标系约定都用 C# 重新实现，所有网络通过 ONNX 和 Unity Inference Engine 运行。
   - `configs/robot_interface.yaml` 是两侧共同的唯一真源。一致性测试逐层对照录制的 Isaac 轨迹。
7. **游戏**（`unity/Assets/Scripts/Runtime/`）。Playground 场景有 7 种干扰工具：推、拖、球、载荷、冰面/摩擦区、障碍、
   欺骗性地形（隐藏的坑、会碎的冰）。HUD 显示实时惊讶度、世界模型卡片、前方风险图，以及领先 0.5 秒的机器人“幽灵”。
8. **Claude 飞行员**（`Runtime/Pilot/`、`Editor/Mcp/`）。
   - 路线 A：Claude Code 通过 MCP 工具下达高层指令。路线 B：游戏内智能体调用 Messages API，并把推理过程流式显示在 HUD 上。
   - 世界模型带着策略一起“想象”每条指令，一旦预测会摔倒就否决。
   - 智能体看到的要么是关卡自身的列表（MAP），要么只有 Go2 的摄像头画面（CAMERA）。

## 结果
所有数字都来自各小节标题里链接的实验 README。

### 鲁棒策略（[`experiments/v2_eval`](experiments/v2_eval/README.md)）
Isaac Lab，每个策略 512 个环境，回合 20 秒；成功 = 基座未触地。v1 是 Isaac Lab 自带的粗糙地形 PPO 策略。

| 场景 | v1 | v2 学生 |
|---|---:|---:|
| 脚摩擦 μ 1.0 | 97.1 % | 98.0 % |
| 脚摩擦 μ 0.1 | 52.0 % | **90.4 %** |
| 脚摩擦 μ 0.05 | 33.8 % | **83.0 %** |
| t = 5 s 时 μ 1.0 → 0.1 | 63.9 % | **89.8 %** |
| 每 3–5 秒一次、≤ 1.0 m/s 的推搡 | 94.7 % | 94.7 % |

### 惊讶检测（[`experiments/w5_surprisal`](experiments/w5_surprisal/README.md)）
事件发生后 2 秒内的检出率，在干净行走每 10 分钟 1 次误报的条件下：

| 事件 | v1 | v2 |
|---|---:|---:|
| 推 0.5 m/s（同一步内检出） | 97 % | 99 % |
| 推 1.0 m/s | 100 % | 100 % |
| 四脚 μ → 0.05 | 96 % | 96 % |
| 四脚 μ → 0.1 | 90 % | 81 % |
| 单脚 μ → 0.05 | 48 % | 21 % |
| *消融：动力学训练数据含冰，μ → 0.1* | *3.6 %* | *0.5 %* |

![各事件周围的标准化惊讶度](experiments/w5_surprisal/surprisal_events.png)

### 摔倒预测（同一 README，§3）
| | 世界模型摔倒头 | 基座倾角基线 |
|---|---:|---:|
| AUROC，0.5 秒视野 | 0.995–0.997 | 0.940–0.955 |
| AUROC，1 秒视野 | 0.972–0.978 | 0.900–0.912 |
| AUROC，深层隐藏坑（分布外） | 0.888 | 0.770 |

在 1 % 误报下，99–100 % 的摔倒会在发生前被标出，中位提前量约 1 秒，也就是预测头的视野上限。

### 地形风险（[`experiments/w6_terrain_risk`](experiments/w6_terrain_risk/README.md)、[`w6_ice_risk`](experiments/w6_ice_risk/README.md)）
在未见过的地形上 AUROC 为 0.906（95 % 置信区间 0.891–0.918），对比：块内最陡台阶 0.835；世界模型摔倒头 0.983
（它还能看到机器人状态）。加上可见冰面标记后，冰面场景 AUROC 为 0.91，没有该标记时只有 0.75–0.79。

闭环：预测前方风险较高时，v2 策略放慢为谨慎步态。

| 方案 | 谨慎时间 | 每 100 m 摔倒数 | 平均速度 |
|---|---:|---:|---:|
| 无 | 0 % | 1.44 | 0.50 m/s |
| 风险触发（10 % 阈值） | 28 % | 0.92（−36 %） | 0.43 m/s |
| 风险触发（20 % 阈值） | 46 % | **0.78（−46 %）** | 0.38 m/s |
| 随机，谨慎时间相同 | 40 % | 1.28（−11 %） | 0.39 m/s |
| 始终谨慎 | 100 % | 1.34（−7 %） | 0.22 m/s |

![地形高度与预测摔倒风险](experiments/w6_terrain_risk/heatmap_test.png)

### 对警报做出反应有用吗？实验 1（[`experiments/w8_closed_loop`](experiments/w8_closed_loop/README.md)）
预先登记的检验：警报后机器人保持 2 秒谨慎步态。它必须既优于“什么都不做”，也优于“联动对照”（把同样的警报在随机时刻重放），
并做 Holm 校正。

- **两个引擎的结论：未达标。** 检测器本身有效（Isaac 中四脚 μ 下降后警报中位延迟 0.2–0.75 秒；Unity 中 2 秒内检出 72–99.5 %），
  但谨慎步态从未优于联动警报。
- Isaac，v1 在 μ 0.05：相对“无”生存率 +9.6 个百分点（Holm p 0.002），相对联动 +5.2（不显著）。v2 无效果，且重置历史有害（−3.0 个百分点）。
- Unity，v2 在 μ 0.05：相对“无” +7.2 个百分点（Holm p 0.016），其中联动警报就拿到 +6.2。
- 有帮助的是**在变化发生之前**就慢下来，因此减速由地形风险而非警报驱动。警报用于 HUD、幽灵和飞行员。

### RGB 可见冰面模型（[`experiments/w9_rgb_ice`](experiments/w9_rgb_ice/README.md)）
- 离线评估中，第 3 轮在未见过的外观上通过全部四条预先登记的规则：误减速 0.070（第 1 轮 0.145），走廊 F1 比 HSV 颜色框高 0.47。
- 在 Unity 闭环中，它对 v1 未通过规则：冰上每 100 m 摔倒数为 1.87（无）、1.15（特权标记）、1.63（RGB）、1.58（颜色框）。
  摄像头只恢复了特权标记降幅的 0.34，规则要求 0.50。
- 决定：减速仍使用特权冰面图，摄像头来源保留为演示。

### 迁移到 Unity 物理（[`experiments/unity_eval`](experiments/unity_eval/README.md)、[`experiments/unity_wm`](experiments/unity_wm/README.md)）
**一致性。** 同样的输入得到同样的输出：策略 ONNX ≤ 2.2e-6，观测向量 ≤ 3.6e-7，世界模型输出 7.6e-6，警报完全一致。

**成功率**，两个引擎中相同的场景（Unity 每个策略 64 个环境）：

| 场景 | v1 Isaac | v1 Unity | v2 Isaac | v2 Unity |
|---|---:|---:|---:|---:|
| 脚摩擦 μ 1.0 | 97.1 % | 78.1 % | 98.0 % | 96.9 % |
| 脚摩擦 μ 0.5 | 97.7 % | 71.9 % | 97.7 % | 92.2 % |
| 推搡 | 94.7 % | 65.6 % | 94.7 % | 92.2 % |
| 脚摩擦 μ 0.1 | 52.0 % | 26.6 % | 90.4 % | 73.4 % |
| 脚摩擦 μ 0.1，谨慎步态 | 73.0 % | 28.1 % | 88.9 % | 89.1 % |

**Unity 中的惊讶检测器。** Isaac 的阈值在 Unity 干净行走上的误报是预算的 6–13 倍。用 Unity 数据重新校准后满足预算，
2 秒内仍能检出 μ ≤ 0.1 的冰面 89–96 %，推搡 100 %。

### Claude 飞行员（[`experiments/claude_pilot`](experiments/claude_pilot/README.md)、[`vision`](experiments/claude_pilot/vision/README.md)）
- 想象位置与真实基座位置在 2 秒后相差 2–9 cm。持续前瞻让机器人在 40 cm 深的坑前 0.47 m 处停下；关掉安全层后同样的指令会掉进坑里
  （4 个回合的演示，不是统计结果）。
- **MAP 对 CAMERA**（Haiku 5.5，低推理强度）。Gauntlet 关卡，8 种布局 × 2：MAP 15/16，CAMERA 5/16（配对 p 0.006）。
  十关阶梯，每关 3 个种子：MAP 22/30，CAMERA 15/30。第 1–5 关持平（各 13/15）；第 6–10 关 MAP 9/15，CAMERA 2/15。

## 发现
1. **异常检测器只该学习正常物理。** 用含冰的数据训练后，动力学模型能预测冰，也就不再对冰感到惊讶（冰检出率 0.5–17 %，而不是 81–96 %）。
2. **检测阈值无法在模拟器之间迁移。** 模型本身能迁移到浮点精度，但残差统计会变，阈值必须在目标引擎的干净数据上重新校准。
3. **鲁棒性训练同时带来迁移能力。** 迁到 Unity 后，v2 在正常地面和推搡下只损失 1–6 个百分点，v1 损失 19–29。
4. **关键是在哪里减速，而不是减多少。** 由风险触发的减速让每距离摔倒数几乎减半，同样幅度的随机减速几乎没用；变化发生后再对警报做反应，并不优于联动警报。
5. **离线的胜利不一定能撑过闭环。** RGB 冰面网络通过了离线规则，却没通过闭环规则。

## 局限
- **仅仿真。** 没有真机部署；Isaac Lab → Unity 只是 sim-to-sim 的替代。
- **弱变化。** 单脚结冰和较小的摩擦下降（μ 0.3）检测效果差。
- **世界模型看到的是几何，不是摩擦。** 冰是在机器人踩上去之后才被发现，而不是之前。
- **闭环判据未达标：** 由警报触发的谨慎步态在两个引擎中都没有达到标准。
- **游戏实验样本较小。** Unity 成功率每个策略只用 64 个环境（标准误约 ±3.7 个百分点）；飞行员实验只用一个小模型、每关 3 个种子。
  更大模型在十关阶梯上的实验，以及前瞻实验在 Unity 侧的部分都没有运行。

## 仓库
```
isaac/        Isaac Lab 任务（v2 教师/学生环境）、训练封装、数据采集、策略评估
models/       世界模型、地形风险模型、RGB 冰面模型（训练、surprisal + CUSUM、评估）
export/       ONNX 导出与一致性测试；可部署模型放在 export/models/
unity/        Unity 6000.3 工程：运行时（控制、世界模型、干扰、飞行员、HUD）、编辑器工具、测试
configs/      robot_interface.yaml：两侧共用的观测、动作和执行器规范
experiments/  每个实验一个文件夹，各带一个记录运行内容与结果的 README
docs/         unity_handoff.md（Unity 侧规范与验证流程）、设计说明
```

环境要求：
- **训练（Linux）：** Isaac Sim 5.1、Isaac Lab 0.54.2、PyTorch 2.7、rsl-rl 3.1.2。全部在一台笔记本 RTX 4070（8 GB）上训练：
  教师 5.5 小时（2.95 亿环境步），学生 1.8 小时，世界模型 37 分钟。
- **游玩（Windows 或 Unity 支持的任意系统）：** Unity 6000.3.8f1，Inference Engine 2.6.1。Claude 飞行员另需 MCP for Unity（路线 A）
  或 `ANTHROPIC_API_KEY`（路线 B）。

主要命令（完整列表和数据路径见 `CLAUDE.md` 与各实验 README）：
```bash
# 鲁棒策略：先教师，后学生
isaac/train_policy.sh BMB-Go2-Rough-v2 4096 0 3000 v2_teacher
isaac/train_policy.sh BMB-Go2-Rough-v2-Distill 4096 0 1000 v2_student \
  --agent rsl_rl_distillation_cfg_entry_point --load_run <teacher run> --checkpoint model_2999.pt
# 世界模型与 surprisal 校准
python -m models.world_model.train --data logs/wm_data/w4_train_nominal --name w4_wm_nominal
python -m models.world_model.evaluate --run logs/wm/<run> --checkpoint model_fall.pt --data logs/wm_data --out experiments/w5_surprisal
# 导出与一致性测试
python export/export_onnx.py --run <log_dir> --variant v2
python -m pytest -v
```

Unity：
1. 打开 `unity/`，运行 `BMB/Sync models`，再运行 `BMB/Build Playground scene`。
2. 进入 Play。F1 列出操作；数字键 1–7 选择干扰工具；P 把控制权交给 AI 飞行员。

测试：189 个 Unity EditMode 测试和一套 pytest 一致性测试。
