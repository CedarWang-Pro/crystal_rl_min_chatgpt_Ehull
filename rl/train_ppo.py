# rl/train_ppo.py
# -*- coding: utf-8 -*-
"""
Single-head Ehull PPO training script (稳健基线版)
- 修复 evaluate_policy 的 Monitor 警告
- 修复导出时 E_hull 为 None 的格式化报错
- 使用 VecNormalize 对观测/奖励做在线归一化，提升训练稳定性
- 一组更适合稀疏奖励/长序列的 PPO 超参
- 兼容 --episodes 与 --timesteps；默认用 timesteps，缺省则以 episodes*1024 估算
- 评估用 deterministic=True，且在相同 VecNormalize 统计下评估
- 导出阶段使用 terminated/truncated 合并判停；对结构做防御性检查
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import time
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.crystal_env import CrystalGenEnv
from utils.cif_export import export_cif


def make_env_fn(surrogate_path: str, horizon: int = 16):
    """返回一个无副作用的工厂函数，便于 make_vec_env 与评估时复用。"""
    def _fn():
        env = CrystalGenEnv(surrogate_path=surrogate_path, horizon=horizon)
        # make_vec_env 默认会包 Monitor，这里返回原始 env；评估时我们手动包 Monitor
        return env
    return _fn


def build_vec_env(env_fn, n_envs=1, monitor_dir=None):
    """创建向量化环境并包上 VecNormalize。"""
    venv = make_vec_env(env_fn, n_envs=n_envs, monitor_dir=monitor_dir)
    # 对 obs/reward 都做归一化（奖励再配合裁剪），更稳
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
    return venv


def evaluate(model: PPO, env_fn, vecnorm: VecNormalize, n_episodes=20):
    """在与训练相同的归一化统计下进行评估，并避免 Monitor 警告。"""
    # 构建一个单环境 + Monitor 的评估 env
    eval_env = Monitor(env_fn())
    # 用训练得到的归一化统计来包 eval_env
    eval_vec = DummyVecEnv([lambda: eval_env])
    eval_vec = VecNormalize(eval_vec, training=False, norm_obs=True, norm_reward=False)
    # 载入与训练相同的统计量
    eval_vec.obs_rms = vecnorm.obs_rms
    # 评估（确定性）
    mean_r, std_r = evaluate_policy(model, eval_vec, n_eval_episodes=n_episodes, render=False, deterministic=True)
    return mean_r, std_r


def rollout_and_export(model: PPO, env_fn, export_dir: str, k: int = 5):
    """用确定性策略跑 k 次轨迹，导出 CIF，并打印 E_hull（若可得）。"""
    os.makedirs(export_dir, exist_ok=True)
    for i in range(k):
        e = env_fn()  # 单环境（非向量化）用于导出
        obs, _ = e.reset()
        terminated = False
        truncated = False
        info = {}
        # 轨迹
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = e.step(action)

        # 从环境对象读取内部状态（你的 env 暴露了这些属性）
        a, b, c, al, be, ga = getattr(e, "lattice", (None,)*6)
        species = list(getattr(e, "species", []))
        frac = np.array(getattr(e, "frac_positions", np.zeros((0, 3))))

        fname = os.path.join(export_dir, f"cand_{i:03d}.cif")
        if (a is not None) and len(species) >= 1 and len(species) == len(frac):
            try:
                export_cif(fname, [a, b, c, al, be, ga], species, frac.tolist())
                ehull = info.get("E_hull")
                if ehull is None:
                    print(f"[Export] {fname}  atoms={len(species)}  E_hull=None")
                else:
                    print(f"[Export] {fname}  atoms={len(species)}  E_hull={float(ehull):.3f}")
            except Exception as ex:
                print(f"[Export] failed: {fname}  reason={ex}")
        else:
            print(f"[Export] skip (invalid structure) atoms={len(species)} len(frac)={len(frac)} lattice_ok={a is not None}")


def main(args):
    # 1) 统一 timesteps
    total_ts = int(args.timesteps) if args.timesteps else int(args.episodes) * 1024

    # 2) 创建训练环境（带 VecNormalize）
    env_fn = make_env_fn(args.surrogate, horizon=16)
    venv = build_vec_env(env_fn, n_envs=1, monitor_dir="runs/monitor")

    # 3) PPO 模型（为稀疏奖励/长序列调整的稳健超参）
    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=3e-5,     # 小 lr 更稳
        n_steps=4096,           # 更长 rollout 提升优势估计质量
        batch_size=1024,        # 大 batch 降低方差
        n_epochs=20,            # 充分更新
        gamma=0.995,            # 重视长期
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,          # 增强探索
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.02,         # 防止骤变
        verbose=1,
        seed=args.seed,
    )

    # 4) 训练
    print(f"[RL] Start training for total_timesteps={total_ts}")
    model.learn(total_timesteps=total_ts)
    os.makedirs("rl", exist_ok=True)
    model_path = "rl/ppo_crystal.zip"
    model.save(model_path)
    # 保存 VecNormalize 统计
    vecnorm_path = "rl/vecnormalize.pkl"
    venv.save(vecnorm_path)
    print(f"[RL] PPO model saved to {model_path}")
    print(f"[RL] VecNormalize stats saved to {vecnorm_path}")

    # 5) 评估（与训练相同的归一化统计）
    mean_reward, std_reward = evaluate(model, env_fn, venv, n_episodes=20)
    print(f"[Eval] mean_reward={mean_reward:.4f} ± {std_reward:.4f}")

    # 6) 导出若干候选结构（确定性策略）
    rollout_and_export(model, env_fn, export_dir="exports/candidates", k=args.export_k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Single-head Ehull PPO training (稳健基线)")
    parser.add_argument("--surrogate", type=str, required=True, help="Path to surrogate/model.joblib")
    parser.add_argument("--timesteps", type=int, default=50_000, help="Total timesteps for PPO learning")
    parser.add_argument("--episodes", type=int, default=1000, help="(可选) 兼容参数名，如果未显式提供 --timesteps，将使用 episodes*1024 估算")
    parser.add_argument("--export_k", type=int, default=5, help="导出候选结构数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()
    main(args)
