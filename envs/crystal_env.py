import gymnasium as gym  # 确保正确导入 gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Any, List, Tuple, Union
from surrogate.api import Surrogate
from utils.structure_ops import (
    default_lattice, clamp_lattice, unitcell_volume, composition_fraction, density, simple_wyckoff_positions
)
from utils.chemistry_rules import basic_validity

ALLOWED_ELEMENTS = ["Na", "O", "Ni", "Co", "Mn"]  # 可自行扩展


# ---------- 工具：统一把预测输出转换为 float(Ehull) ----------
def _as_scalar_ehull(pred: Union[dict, list, tuple, np.ndarray, float, int]) -> float:
    """
    将 Surrogate.predict 的输出统一转换为 Ehull 的 float 标量。
    支持 dict / ndarray / list / 标量等多种返回类型。
    """
    if isinstance(pred, dict):
        for k in ("energy_above_hull", "E_hull", "ehull", "e_above_hull", "energy_above_hull(eV/atom)"):
            if k in pred:
                v = pred[k]
                if isinstance(v, (list, tuple, np.ndarray)):
                    v = np.array(v).ravel()[0]
                return float(v)
        if len(pred) == 1:
            v = next(iter(pred.values()))
            if isinstance(v, (list, tuple, np.ndarray)):
                v = np.array(v).ravel()[0]
            return float(v)
        raise TypeError(f"Prediction dict 不含可识别的 Ehull 键：{list(pred.keys())}")

    if isinstance(pred, (list, tuple, np.ndarray)):
        arr = np.array(pred, dtype=float)
        if arr.size == 0:
            raise ValueError("空预测结果")
        return float(arr.ravel()[0])

    return float(pred)


# --- Single-head Ehull reward (lower is better; 0 is stable) ---
def _reward_from_prediction(pred, clip_min: float = -5.0, clip_max: float = 5.0) -> float:
    """根据预测的 Ehull 计算奖励：reward = -Ehull，并对异常值与范围进行处理。"""
    ehull = _as_scalar_ehull(pred)
    if not np.isfinite(ehull):
        return float(clip_min)
    reward = -ehull
    return float(np.clip(reward, clip_min, clip_max))


class CrystalGenEnv(gym.Env):
    """极简晶体生成环境（改进版）：
    - 动作：Box(7)
      第 0 维为“离散操作选择”的连续代理：四舍五入并裁剪为 {0..4}
         0=调晶格, 1=添加Na, 2=添加TM(随机Ni/Co/Mn), 3=添加O, 4=终止
      第 1~6 维为连续参数，用于调晶格的增量（a,b,c, α,β,γ）
    - 奖励：代理模型预测的 Ehull 的负值（越小越好），非法结构强惩罚；首次放置奖励；空结构终止强惩罚
    - 观测：定长向量 = lattice(6) + composition fraction(len(ALLOWED_ELEMENTS)) + [nsites, nelements, volume, density]
    """
    metadata = {"render_modes": []}

    # —— 关键阈值与奖励 shaping 参数 ——
    min_atoms_before_term: int = 2        # 少于该数目时不允许终止
    illegal_penalty: float = -1.0         # 非法结构强惩罚
    empty_end_penalty: float = -2.0       # 空结构终止的兜底强惩罚
    step_penalty: float = -0.01           # 每步微小惩罚（鼓励少步完成）
    first_atom_bonus: float = 0.2         # 第一个原子放置成功的小奖励
    wyckoff_resample_tries: int = 5       # 若放置非法，尝试重采样 Wyckoff 位点以挽救

    def __init__(self, surrogate_path: str, horizon: int = 16):
        super().__init__()
        self.surr = Surrogate(surrogate_path)
        self.horizon = horizon
        self.wyckoff_pool = np.array(simple_wyckoff_positions(), dtype=float)

        # 动作空间
        low = np.array([-0.49] + [-0.2] * 6, dtype=np.float32)
        high = np.array([4.49] + [0.2] * 6, dtype=np.float32)
        self.action_space = spaces.Box(low=low, high=high, shape=(7,), dtype=np.float32)

        # 观测空间
        obs_dim = 6 + len(ALLOWED_ELEMENTS) + 4
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32)

        self.reset(seed=None)

    # --------- core env API ---------
    def reset(self, seed: int | None = None, options: Dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.t = 0
        self.lattice = default_lattice()
        self.species: List[str] = []
        self.frac_positions: List[List[float]] = []
        obs = self._obs()
        info: Dict[str, Any] = {}
        return obs, info

    def step(self, action: np.ndarray):
        # 处理 action：第 0 维为操作选择（四舍五入并裁剪到 0..4），后面 6 维为连续参数
        op_raw = float(action[0])
        op = int(np.clip(np.round(op_raw), 0, 4))
        param = action[1:]  # 6 维

        self.t += 1
        info: Dict[str, Any] = {}
        terminated = False
        truncated = False
        reward = 0.0

        prev_n_atoms = len(self.species)

        # ---- 执行动作 ----
        if op == 0:  # 调晶格
            for i in range(3):
                self.lattice[i] += float(param[i])  # a,b,c
            for i in range(3):
                self.lattice[3 + i] += float(30.0 * param[3 + i])  # 角度小变化放大
            self.lattice = clamp_lattice(self.lattice)

        elif op in [1, 2, 3]:  # 添加元素
            if op == 1:
                el = "Na"
            elif op == 2:
                el = self.np_random.choice(["Ni", "Co", "Mn"])
            else:
                el = "O"

            # 先尝试从 wyckoff 池中选点，并把分数坐标裁剪到 [0,1)
            placed = False
            pos = None
            for _ in range(self.wyckoff_resample_tries):
                pos_try = np.array(self.wyckoff_pool[self.np_random.integers(len(self.wyckoff_pool))], dtype=float)
                pos_try = np.mod(pos_try, 1.0)  # 裁剪分数坐标到 [0,1)
                # 先临时“假设放置”，做一次快速合法性检查（当已有 >=1 原子时才检查）
                tmp_species = self.species + [el]
                tmp_frac = np.vstack([np.asarray(self.frac_positions, dtype=float), pos_try.reshape(1, 3)]) if len(self.species) > 0 else pos_try.reshape(1, 3)

                if len(tmp_species) >= 2:
                    if basic_validity(tmp_frac, tmp_species, self.lattice):
                        pos = pos_try.tolist()
                        placed = True
                        break
                else:
                    # 放第一个原子，不需要相对距离检查
                    pos = pos_try.tolist()
                    placed = True
                    break

            if not placed:
                # 仍未找到合法位置：最后再强行裁剪一次作为尝试
                pos = np.mod(self.wyckoff_pool[self.np_random.integers(len(self.wyckoff_pool))], 1.0).tolist()

            self.species.append(el)
            self.frac_positions.append(pos)

        elif op == 4:  # 终止
            if len(self.species) < self.min_atoms_before_term:
                # 屏蔽过早终止：不给 done，小惩罚，提示原因
                reward += -0.1
                info["term_reason"] = "early_term_blocked"
            else:
                terminated = True
                info["term_reason"] = "terminate"

        # ---- 合法性检查（若已有 >=2 原子才检查）----
        valid = True
        if len(self.species) >= 2 and not terminated:
            positions_frac_np = np.asarray(self.frac_positions, dtype=float)  # (N,3)
            valid = basic_validity(positions_frac_np, self.species, self.lattice)

        if not valid:
            # 非法：强惩罚并结束
            reward = self.illegal_penalty
            terminated = True
            info["term_reason"] = "illegal"

        # ---- 计算奖励（只有未非法终止时基于 surrogate 给奖励）----
        # 基础每步惩罚，鼓励少步到达
        reward += self.step_penalty

        if not terminated and valid:
            # 构造状态并用 surrogate 预测
            state = self._state_summary()
            try:
                pred_raw = self.surr.predict(state)  # 可能返回 dict / ndarray / 标量
                rr = _reward_from_prediction(pred_raw)
                reward += rr
                # info 填充预测（两个常用键都写上，方便外部读取）
                if isinstance(pred_raw, dict):
                    info.update(pred_raw)
                    try:
                        eh = _as_scalar_ehull(pred_raw)
                    except Exception:
                        eh = None
                else:
                    eh = _as_scalar_ehull(pred_raw)
                if eh is not None:
                    info.setdefault("E_hull", float(eh))
                    info.setdefault("energy_above_hull", float(eh))
            except Exception as ex:
                # 预测失败时给一个稳健的负奖励，避免崩溃
                reward += -1.0
                info["surrogate_error"] = str(ex)

        # 首原子奖励：从 0 -> 1
        if prev_n_atoms == 0 and len(self.species) == 1:
            reward += self.first_atom_bonus

        # ---- 步数截断 ----
        if self.t >= self.horizon and not terminated:
            truncated = True
            info["term_reason"] = "max_steps"

        # ---- 空结构兜底强惩罚（只在 episode 真结束时：terminated 或 truncated）----
        if (terminated or truncated) and len(self.species) == 0:
            reward += self.empty_end_penalty
            info.setdefault("term_reason", "empty_end")

        # ---- 额外 info ----
        info["valid"] = valid
        info["op"] = op
        info["n_atoms"] = len(self.species)

        obs = self._obs()
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ---------- 状态/观测 ----------
    def _state_summary(self) -> Dict[str, Any]:
        a, b, c, al, be, ga = self.lattice
        vol = unitcell_volume(a, b, c, al, be, ga)
        comp_frac = composition_fraction(self.species)
        dens = density(self.species, vol)
        nelems = len(set(self.species))
        nsites = len(self.species)
        sgn = 166.0  # R-3m 作为占位
        return {
            "nelements": float(nelems),
            "nsites": float(nsites),
            "volume": float(vol),
            "density": float(dens),
            "spacegroup_num": float(sgn),
            "composition_frac": comp_frac
        }

    def _obs(self) -> np.ndarray:
        a = np.array(self.lattice, dtype=np.float32)
        comp = composition_fraction(self.species)
        comp_vec = np.array([comp.get(el, 0.0) for el in ALLOWED_ELEMENTS], dtype=np.float32)
        s = self._state_summary()
        tail = np.array([s["nsites"], s["nelements"], s["volume"], s["density"]], dtype=np.float32)
        return np.concatenate([a, comp_vec, tail], axis=0)
