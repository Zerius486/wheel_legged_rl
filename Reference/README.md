# 参考资料

本目录原本存放本地克隆的参考仓库与文献 PDF。为保持仓库精简，以下统一改为外部链接与文献索引；如需本地查阅，可按链接在 `Reference/` 目录下自行 `git clone`（`.gitignore` 已忽略本目录下除 `README.md` 以外的全部内容）。

## GitHub 参考仓库

| 项目 | 仓库链接 | 参考分支 / 提交 | 说明 |
| --- | --- | --- | --- |
| `fudan_rl_wheel_leg` | <https://github.com/yly-true/fudan_rl_wheel_leg> | `main` @ `8204e85` | 基于 Isaac Gym Preview 4 的轮腿强化学习工程（含 `plane`、`jump`、`mujoco`）；本仓库 `model3` 跳跃任务的奖励设计（`jump_env_cfg.py`、`mdp/rewards.py`）参考了该仓库 |
| `wheeled-legged_RL` | <https://github.com/scutrobotlab/wheeled-legged_RL> | `main` @ `1a26356` | 华南理工大学华南虎战队（SCUT Robot Lab）26 赛季轮腿步兵 RL 训练仓库，基于 Isaac Sim + Isaac Lab + RSL-RL（含 PPO / DreamWaQ / HIMLoco / NP3O、腾空-落地状态机、小陀螺平移及 TorchScript / ONNX 导出参考） |

## 参考文献与开源技术资料

- 陈阳, 王洪玺, 张兰勇. *轮腿式平衡机器人控制*. 信息与控制, 2023, 52(5): 648–659. DOI: `10.13976/j.cnki.xk.2023.2533`（哈尔滨工程大学智能科学与工程学院；五连杆轮腿动力学建模、LQR 与 VMC 控制参考）
- 上海交通大学交龙战队. *RM2025 串联腿平衡步兵机械开源*（2025 年 RoboMaster 串联腿平衡步兵机械结构、髋关节传动与研发迭代参考文档）
