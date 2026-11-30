# center50 首键选色、接近与纠偏诊断

用已有的 `buttons-center50.4GkaZH` 第 5000 步权重，回答两个问题：同一张桌上，换首键指令后机械臂是否转向对应按钮？如果已经在接近正确按钮，手被横向带偏后能否重新对准？整套实验只做推理，新增的数据保存在验证划分。

## 在实验服务器上跑一轮

在已能运行 `center50` 的 Linux 节点上，激活原 `buttons-sim` 环境。保留原来可用的 CoppeliaSim、PyRep、RLBench 及渲染配置。首次搭建可跟随[环境说明](README.md)。以下从独立 checkout 运行，模型继续使用原来微调所用的 MemoryVLA checkout 和 Python 环境。

```bash
export LAB="${LAB:-$HOME}"
export WORK="${WORK:-$LAB/rlbench-memoryvla}"
git clone --branch codex/rlbench-button-diagnostics --single-branch \
  https://github.com/1saachen/memoryvla-server-tools.git "$WORK/server-tools-diagnostics"
export PLAN="$WORK/server-tools-diagnostics/rlbench_buttons"

conda activate buttons-sim
export SIM_PYTHON="$(command -v python)"
export MEMVLA_REPO="${MEMVLA_REPO:-$LAB/MemoryVLA}"
export MEMVLA_PYTHON="${MEMVLA_PYTHON:-$LAB/envs/memvla/bin/python}"
export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-$WORK/coppeliasim}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
checkpoint="$WORK/runs/buttons-center50.4GkaZH/checkpoints/step-005000-epoch-00-loss=0.0390.pt"
run_dir="$WORK/evals/button-diagnostic-$(date +%Y%m%d-%H%M%S)"
```

将 `checkpoint` 指向实际 `.pt` 文件，保留原运行目录中的 `config.json` 和 `dataset_statistics.json`。若调度器已分配推理 GPU，模型继承 `CUDA_VISIBLE_DEVICES`。独占节点可用 `BUTTONS_DIAG_MODEL_GPU` 单独指定推理卡 UUID。默认沿用 checkpoint 的记忆容量，固定闭合夹爪，每个模型动作后重新取图。

```bash
# 已配置 Xvfb 软件渲染的节点。使用 VirtualGL 的节点沿用已验收的 EGL 设备，见下一段。
xvfb-run -a -s '-screen 0 1024x768x24' \
  bash "$PLAN/run_button_diagnostics.sh" "$checkpoint" "$run_dir" 1 47
```

使用原 `run_eval.sh` 的 NVIDIA 渲染环境时，沿用对应驱动库的 `LD_LIBRARY_PATH` 和 `__EGL_VENDOR_LIBRARY_FILENAMES`，清除 `LIBGL_ALWAYS_SOFTWARE` 与 `LIBGL_ALWAYS_INDIRECT`。将上面命令中的 `bash` 换成 `/opt/VirtualGL/bin/vglrun -d egl5 bash`，`egl5` 改为分配的渲染设备。已有可用显示服务的会话可以直接运行 `bash` 入口。

`1 47` 表示一个验证布局、一个推理种子。每个布局采集顺序 0 / 2 / 5 的三条成功专家示范，三种首键分别为蓝、绿、粉。每个布局与推理种子的组合产生 15 个接管或自主回合。小批次跑通后，使用新输出目录，把末尾参数换成例如 `3 7 47 107`。采集基础种子默认为 `20261130`；需要独立批次时另设 `BUTTONS_DIAG_COLLECTION_SEED`。同一采集种子会重现相同布局前缀，不能把两次这样生成的结果合计为独立布局。

## 怎么读结果

选色对照用「蓝→绿→粉」和「粉→绿→蓝」。同一个布局内，两条指令共用种子，用两枚按钮的实际世界坐标定义比较方向，因此键排列成斜线时也能测。接管测试中的左右偏移则垂直于起始末端到当前目标的水平连线。这里的首触成功率采用 100 个接管后动作的预算，历史全程 800 步评估使用不同分母和终止条件。

| 先打开的文件 | 它衡量什么 | 判读 |
| --- | --- | --- |
| `first-color/summary.json` | 专家去蓝与去粉时，实际水平运动从哪一步开始分开；模型看到完全相同的画面历史、只换指令时，水平动作命令分开多少 | 默认沿两键连线，专家位移差连续 3 步达到 5 mm 才建立参照。查看两条参考历史各自的 `projection_mm` 和 `response`。没有可辨别的专家分叉时，该布局记为未决。 |
| `color-rollouts/summary.json` | 同一布局、初始手位和种子，从起点自主执行时，两种指令下的**实际位移** | 在专家确认分叉的同一步比较。查看 `sides`、`own_target_xy_progress_mm` 和 `outcome_counts`。`both_on_own_expert_side` 表示两个条件分别走到各自专家轨迹的一侧，只代表这个时间点的方向。默认小于 1 mm 的相对响应、过早结束或起点不匹配会单列。 |
| `recovery/summary.json`、`episodes.jsonl` | 从起点、专家接近中点、触发前 5 步三处开始控制时，模型能否按对首键 | 比较 `arms.start`、`arms.middle` 和 `arms.late` 的 `first_correct / policy_started`，同时看 `planned`、首触前 IK 与其他结束原因。交接前模型逐帧接收专家观察，交接时不清空记忆。每组交接后最多执行 100 个模型动作，首次触发即停止。 |
| `recovery/pairs.jsonl` | 中途交接时，额外将手往接近方向的左侧或右侧带偏，能否主动回正 | 默认偏移 ±20 mm；与相同条件下的零偏移对照配对。先看 `eligible`、`actual_paired_offset_mm` 和可测对数，再看第 1、5 步的实际纠偏与目标距离变化。按键是否正确单独记录。 |

若专家轨迹明确分叉，模型离线换指令反应微弱、在线也走向同一侧，优先检查颜色指令与目标位置的对应。若换色能选对侧、近处接管也能按对，但加入偏移后难以回正，下一轮可以比较原示范和加入少量专家纠偏示范的微调效果。汇报时按布局和种子保留配对，列出有效分母、未决与失败。单个布局适合检查流程。

## 已有共享验证数据时单独运行

`data` 指向含 `val/` 的 NPZ 根目录。每个编号下，`order0`、`order2`、`order5` 必须来自同一布局。原 `center50/val` 是按顺序独立采样的，文件编号相同不足以配成一对。可沿用本入口生成的 `data/`。采集中断时，用原输出路径、基础种子与数量对相同的 `collect.py --shared-layout` 命令加 `--resume`。已完成的阶段可以复用，重新运行诊断阶段时给它新的结果目录。

```bash
data="$run_dir/data"
out="$run_dir/recheck-$(date +%Y%m%d-%H%M%S)"
python "$PLAN/diagnose_first_color.py" "$data" "$out/first-color" \
  --checkpoint "$checkpoint" --layouts 1 --orders 0 5 --policy-seeds 47
# 下条在与采集相同的 Xvfb / VirtualGL 环境内执行。
python "$PLAN/diagnose_recovery.py" "$data" "$out/recovery" \
  --checkpoint "$checkpoint" --layouts 1 --orders 0 2 5 --policy-seeds 47 \
  --offset-mm 20 --horizon 100 --measure-steps 5
python "$PLAN/compare_color_rollouts.py" --data "$data" \
  --first-color "$out/first-color" --recovery "$out/recovery" --output "$out/color-rollouts"
```

只做专家标定时，第一条命令可省略 `--checkpoint`，用 CPU 读取离线 NPZ 即可。三个 Python 入口均支持 `--help`。一键运行目录另含 `tools_commit.txt`、采集和各阶段日志；交接时提供该目录及服务器上的 checkpoint 路径。
