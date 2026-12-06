# 持续学习中训练队友的选择：代码说明

本工程基于 [MEAL 作者代码](https://github.com/TTomilin/MEAL) 的 `ed1ce97` 版本。保留原项目的 MIT 许可证和训练实现，在 `experiments/partner_selection/` 加入本课题的实验流程。主算法采用 MEAL 的 PPO 本方智能体；队友是加载后冻结的 BRDiv 策略。**目前没有安装依赖，也没有运行强化学习环境或正式结果。**

## 这份代码能做什么

| 实验 | 入口 | 产物 |
| --- | --- | --- |
| 同一旧经历后的第一批 11 条等预算分支 | `suite` | 4 个单选、6 个双选、1 个均匀训练；每组的 E 与 A/B/C 回测、短测和训练曲线 |
| 换候选池复测均匀轮练 | `suite --uniform-only` | 均匀组的训练曲线、旧队友逐位遗忘记录和训练检查点 |
| 不同旧经历 | `suite --history ...` | 在相同旧队友集合中改变到来顺序后，重复 11 条分支 |
| 已有持续学习方法 | `suite --method ft/ewc/er_ace` | 普通微调、Online EWC、经验回放类 ER-ACE 的同预算比较 |
| 当前回报能否预测训练价值 | `analyse` | 短测均值、UPD 式回报方差选中的单选/双选，与事后最佳、均匀组比较 |
| 少量试训练能否预示遗忘 | `suite --micro-probe-updates ...` | 每位候选从相同检查点短训、回测旧队友，然后撤回更新；分析其预测信号与成本 |
| 把探测成本计入总预算 | `suite --cost-aware-selectors` | 选择组先支付探测交互，再用剩余预算训练；预算向下取整，对选择组保守 |
| 动态方差选人 | `suite --dynamic-refresh-updates ...` | 固定候选池内定期重新探测、优先训练高方差的两位队友 |
| 未来学习与连续多轮选人 | `suite --future-updates ...`、`sequence` | 共同后续队友 F 或多个候选池连续到来时的回测 |

**完整 UPD 与“UPD 式方差”不同。** [UPD 作者工程](https://git.cai.simtech.uni-stuttgart.de/public-projects/UPD)还会在线生成训练伙伴。本工程的方差对照只在事先固定的候选池中选人；要比较完整 UPD，需另将其伙伴生成器接到相同历史、预算和回测协议中。不能把本工程的固定池对照写成“复现完整 UPD”。

## 工程结构

- `experiments/partner_selection/bank.py`：冻结队友清单、互不重叠的旧队友／候选／评测划分、同架构权重加载。
- `planning.py`：单选、双选、均匀训练的更新步安排与等预算核对。
- `runtime.py`：连续 PPO 训练、从同一起点复制分支、探测、旧队友与未见队友回测、连续多轮选择。
- `analysis.py`：按预先固定的保留线与最低收益分析结果，并用独立种子确认事后最优的收益。
- `plots.py`：根据一组 11 条分支结果画“选择对均匀”“保留要求改变人选”“短测对后续结果”三张主图。
- `cli.py`：服务器命令行入口。
- `tests/test_partner_selection.py`：无需环境依赖即可运行的分支预算、划分与分析检查。

为了让均匀训练的对照公平，修改了 MEAL 的 `experiments/partner_adaptation/train_ego.py`：一个训练阶段内可以按预定更新步切换冻结队友，同时**保留同一个 PPO 优化器状态**。所有分支从旧经历后的同一参数、优化器和持续学习状态出发；旧经历各阶段也连续传递状态。主实验使用**单输出头、不给队友身份编号**，避免模型直接按已知队友身份调用不同输出头。

Online EWC 的参数重要性在本工程中沿着**当前冻结队友实际行动**得到的轨迹估计；原工程相应示例用空动作代替伙伴动作，不能直接当作真实合作数据上的重要性。每次运行都保存 `run_config.json`，目录名含配置与伙伴清单的短哈希，避免不同预算或短测长度覆盖结果。

## 放到服务器后先准备什么

1. 使用独立的 Python **3.10 或更新版本**环境安装当前工程的依赖：`python -m pip install -e .`。不要混用以前运行 MACPro 的 Python 3.7 环境。MEAL 的 JAX 加速安装按服务器环境另行处理。
2. 每张布局当前自带 **3 个 BRDiv 学习队友**。一个候选池若设 3 位旧队友、4 位候选、2 位评测队友，至少需要 9 份不同的冻结策略。可用作者的生成入口 `python -m experiments.partner_adaptation.partner_generation.run` 另训练同架构、不同种子的队友库，然后筛查它们是否能正常合作。仓库的旧 `scripts/run_teammate_generation.sh` 指向已改名的模块；以这里给出的 Python 模块入口为准。

   队友生成器现在默认每 **20 次 PPO 更新**打印一次进度，报告已完成比例、已用小时、预计剩余小时和当前 GPU 显存占用，并将相同数据写入本次运行目录的 `progress.jsonl`。第一次报告在第 1 次更新完成后；从第二次报告起，剩余时间才根据实际更新速度估算。可用 `--progress-every-updates 10` 调整间隔。若输出经过 `tee`，建议用 `python -u -m experiments.partner_adaptation.partner_generation.run ...` 保持普通打印及时显示。显存数来自 `nvidia-smi`，是该物理 GPU 的总占用，可能包括其他进程。**修改只对新启动的训练有效，当前正在运行的进程不会加载新代码。**
3. 把选定的权重与每次生成的 `config.pckl` 一起保存，建立冻结队友清单。不要把评测队友放进候选池；不要用结果倒过来挑出特别有利的一池。
4. 先固定旧能力最多允许下降多少、相对均匀组至少提高多少。把这些数写入单独的阈值 JSON，正式结果出来后不再调整。

下列命令只展示**用法**，现在没有执行。假设生成的权重目录分别为 `checkpoints/source1`、`checkpoints/source2` 和 `checkpoints/source3`：

```bash
python -m experiments.partner_selection.cli make-bank \
  --sources checkpoints/source1 checkpoints/source2 checkpoints/source3 \
  --layout cramped_room --out configs/partner_bank.json \
  --old-count 3 --candidate-count 4 --eval-count 2 --pool-count 1 --seed 17

python -m experiments.partner_selection.cli plan \
  --bank configs/partner_bank.json --pool pool0 --budget-updates 16

python -m experiments.partner_selection.cli suite \
  --bank configs/partner_bank.json --pool pool0 --seed 0 \
  --method ft --old-stage-updates 8 --budget-updates 16 \
  --eval-interval-updates 4 --out results/partner_selection
```

`make-bank` 只做**固定划分**，不会判定某位队友的策略质量。先人工或通过预实验筛查候选可用性，再冻结清单。默认更新步数用于验证流程；正式训练预算须在预实验中确定并固定。`budget-updates` 必须能被 4 整除；如果设置 `block-updates`，还须能被 `4 × block-updates` 整除。

`suite` 现在会在旧经历、11 条主对照及可选训练分支中打印已完成的更新步、累计环境步、已用与预计剩余小时，以及 `CUDA_VISIBLE_DEVICES` 指定的物理 GPU 利用率和显存占用。默认每 10 次更新报告一次，并在每段的第 1 次及最后 1 次更新报告；可用 `--progress-every-updates 5` 调整。相同记录写入结果目录的 `progress.jsonl`。预计时间按截至当前的全部用时和已完成更新估算，因此包含已经发生的编译与评测开销；初期样本少时仍会波动。GPU 利用率是**瞬时采样**，显存是该物理 GPU 的**总占用**，可能含其他进程；已经启动的 Python 进程不会加载后来更新的代码。

### 换池复测均匀轮练

准备一份新的队友清单，沿用原来的地图、A/B/C 和 E，在新候选池中登记四份同架构冻结策略。原清单和旧运行目录用于核对检查点来源。下面以 seed 0 为例，`HISTORY_CHECKPOINT` 指向该种子自己保存的 `history_state.pkl`。

```bash
python -u -m experiments.partner_selection.cli suite \
  --bank configs/partner_bank_pool1.json --pool pool1 --seed 0 \
  --uniform-only --history-checkpoint "$HISTORY_CHECKPOINT" \
  --method ewc --num-envs 32 --num-steps 400 \
  --old-stage-updates 7812 --budget-updates 3904 \
  --eval-episodes 32 --eval-interval-updates 800 --progress-every-updates 100 \
  --out results/partner_selection_uniform_pool1
```

`--history-checkpoint` 读取本工程生成的可信快照及同目录的 `run_config.json`，恢复参数、优化器和持续学习状态，并沿用旧阶段的更新步计数。省略该参数时，从头训练 A→B→C。每位新候选分到 976 次更新。`uniform.json` 保存训练与逐次评测，`old_partner_retention.json` 保存每位旧队友相对于训练前的掉分、首次少送至少 0.5 汤和 1 汤的更新点，以及从首次触发到终点的恢复量。恢复量为负表示继续退步。`uniform_checkpoints/` 保存回测点的完整训练状态。

新增的均匀组会在训练前记录候选编号、权重来源和轮换顺序，并按终点评测的种子与局数回测每位候选。已跑完的旧结果可直接用原检查点补测。下一条命令生成逐种子并排对照，包含 A/B/C 曲线、两池各四位候选的训练前后成绩与变化，以及 E1/E2 的终点成绩。每个 `--pair` 依次填写该种子的旧池、新池结果目录，可重复添加其他种子。

```bash
JAX_PLATFORMS=cpu python -u -m experiments.partner_selection.cli compare-uniform \
  --pair "$OLD_RUN" "$NEW_RUN" --out results/partner_selection_uniform_pool1/paired.md
```

首批 11 条分支比较相同的**正式训练预算**。开启 `--cost-aware-selectors` 后，短测选择组从相同的总交互额度里扣掉探测成本，剩余训练更新步向下取整到可均分的数量；因此选择组的实际总交互步不会超过均匀组，结果文件会分别记录两项成本。

正式分支默认每 4 次更新回测一次旧队友与未见队友 E，同时在分支末评测所有候选训练队友。若开启共同后续队友 F，还会在学习 F 前后分别测与 F、旧队友和 E 的成绩。分析程序按配置标识分组；改变预算、短测局数或伙伴清单后不会把结果误合并。独立确认中出现任何旧能力保留失败，都单独报告，不能筛掉失败种子后宣称收益得到确认。

确定阈值后，按 `configs/thresholds.example.json` 的格式准备阈值文件，再运行：

```bash
python -m experiments.partner_selection.cli analyse \
  --bank configs/partner_bank.json \
  --results results/partner_selection \
  --thresholds configs/thresholds.json \
  --out results/partner_selection/first_batch_analysis.json

python -m experiments.partner_selection.cli plot \
  --bank configs/partner_bank.json \
  --suite-folder results/partner_selection/一次suite输出的目录名 \
  --thresholds configs/thresholds.json \
  --out-dir results/partner_selection/figures
```

多批候选依次到来时，先为各批准备互不重叠的队友，再分别运行 `--selector uniform`、`--selector variance_top1`、`--selector variance_top2` 等：

```bash
python -m experiments.partner_selection.cli sequence \
  --bank configs/partner_bank.json --pools pool0,pool1 \
  --selector variance_top2 --seed 0 --out results/partner_selection

python -m experiments.partner_selection.cli analyse-sequence \
  --bank configs/partner_bank.json \
  --results results/partner_selection \
  --thresholds configs/thresholds.json \
  --out results/partner_selection/sequence_analysis.json
```

## 第一次运行应怎样验收

先以较短预算跑通一池的 11 条分支，检查：所有分支初始网络与优化器状态相同；每条总训练更新步相同；单选／双选／均匀组的实际队友暴露次数符合安排；旧队友 A/B/C 的训练前成绩一致；评测池 E 始终未进入训练。以上通过后，再固定正式预算、候选池和重复种子。

在正式分支之前，可运行 `screen-bank` 检查队友池。它从**同一随机本方初始权重**出发，分别与 A/B/C 和四位候选训练相同更新次数，再把每份训练后的本方策略与这七位队友逐一测试，形成回报矩阵。E 评测队友不会参与筛查。每完成一位就保存 `screening.json` 和该位本方策略，并在控制台报告已用小时及剩余小时；中断后用同一命令可以跳过已完成的回应。**矩阵用于识别明显无效或重复的训练队友，不自动宣称有七种不同打法；筛查后的本方权重不得进入正式实验。**

先用很短的运行检查入口，再根据本方能否学会配合标定筛查预算：

```bash
python -m experiments.partner_selection.cli screen-bank \
  --bank configs/partner_bank_draft.json --seed 0 \
  --train-updates 1 --num-envs 8 --num-steps 50 --eval-episodes 2 \
  --out results/partner_screening_smoke

python -m experiments.partner_selection.cli screen-bank \
  --bank configs/partner_bank_draft.json --seed 0 \
  --train-updates 80 --num-envs 32 --num-steps 400 --eval-episodes 32 \
  --out results/partner_screening
```

`train-updates=80` 是预实验起点，每位本方回应策略约用 102.4 万环境步；若匹配队友的回报仍无可辨识提升，须对所有队友统一增加预算。不能根据正式单选结果倒过来调筛查标准。
读矩阵时，行是本方与哪位队友训练，列是最终与哪位队友测试。只有匹配队友能得分、交叉配对又有可重复差别，才说明这些队友可能要求不同的本方回应。单个种子只能用于试运行，判断区分度还需换种子重复；`screen-bank` 不用 E 评测队友的数据。

已有短测脚本：`bash scripts/partner_selection_smoke.sh configs/partner_bank.json pool0`。它仍会触发 JAX 编译和 11 条极短训练，只用于检查端到端运行，不用于论文结果。

纯代码检查可先运行：

```bash
python -m unittest tests.test_partner_selection -v
```

**已知边界：**本工程目前仅对 MEAL 双人 Overcooked 的同架构 BRDiv 冻结队友实现完整训练流程；不把多捕猎者 PP、SMAC 或不同架构的人类／规则策略权重混入这个首次实验。Python 文件已做语法与无环境依赖测试，JAX 训练路径仍须在服务器安装环境后做一次端到端短测。

