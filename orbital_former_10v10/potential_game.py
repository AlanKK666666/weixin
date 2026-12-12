"""Exact 10v10 Orbital Coalition Potential Game & Batched Tensor Feature Builder.

Key advantages:
- Vectorized batch evaluation `potential_batch(assignments)` evaluates G=16..64
  candidate 10v10 joint allocations simultaneously for GRPO training & Best-of-K inference.
- Builds raw structured tensors for OrbitalFormer (Red tokens, HVT tokens,
  Defender tokens + HVT-Defender proximity matrix, and Red-HVT CW physics tensor).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .dynamics import CWConfig, OrbitalCWSolver
from .scenarios import Scenario10v10


@dataclass
class GameConfig:
    t_ref: float = 1200.0
    r_base: float = 2.6
    alpha_def: float = 0.50         # blue defense strength multiplier
    beta_time: float = 0.55
    beta_fuel: float = 0.45
    beta_kin: float = 0.12
    lambda_sync: float = 0.40       # intra-group arrival-time synchronization penalty
    unreachable_penalty: float = 5.0
    def_radius_m: float = 1200.0


class OrbitalPotentialGame:
    """10v10 Orbital Coalition Formation Potential Game."""

    def __init__(
        self,
        scenario: Scenario10v10,
        solver: OrbitalCWSolver | None = None,
        config: GameConfig | None = None,
    ) -> None:
        self.scenario = scenario
        self.cfg = config or GameConfig()
        self.solver = solver or OrbitalCWSolver(CWConfig())
        self.N = scenario.n_red
        self.M = scenario.n_hvt
        self.K = scenario.n_def

        phys = self.solver.solve_all_pairs(
            scenario.red_pos,
            scenario.red_vel,
            scenario.red_fuel,
            scenario.hvt_pos,
            scenario.hvt_vel,
        )
        self.T_min = phys["T_min"]
        self.dv_min = phys["dv_min"]
        self.reachable = phys["reachable"]
        self.rel_dist = phys["rel_dist"]
        self.closing_speed = phys["closing_speed"]
        self.heading_align = phys["heading_align"]

        self.def_count, self.def_strength = self._compute_defense_density()

        t_norm = np.where(self.reachable, self.T_min / self.cfg.t_ref, 3.0)
        f_norm = np.where(
            self.reachable,
            self.dv_min / np.maximum(scenario.red_fuel[:, None], 1e-6),
            1.5,
        )
        kin_adv = np.tanh(self.closing_speed / 1.0)
        self.indiv_cost = (
            self.cfg.beta_time * t_norm
            + self.cfg.beta_fuel * f_norm
            - self.cfg.beta_kin * kin_adv
            + np.where(self.reachable, 0.0, self.cfg.unreachable_penalty)
        )
        self.T_eff = np.where(self.reachable, self.T_min, 2.0 * self.cfg.t_ref)
        self.T_eff_norm = self.T_eff / self.cfg.t_ref

        # Action feasibility mask per satellite: fallback to all-True if none reachable
        self.valid_mask = self.reachable.copy()
        for i in range(self.N):
            if not self.valid_mask[i].any():
                self.valid_mask[i] = True

        # Precompute task reward lookup table R_table[j, count] for count in 0..N
        self.R_table = np.zeros((self.M, self.N + 1), dtype=np.float64)
        for j in range(self.M):
            d_j = self.def_strength[j]
            scale = self.cfg.r_base * scenario.hvt_value[j] * (1.0 + self.cfg.alpha_def * d_j)
            ks = np.arange(self.N + 1, dtype=np.float64)
            self.R_table[j] = scale * np.log2(1.0 + ks / (1.0 + 0.5 * d_j))

        self._model_inputs = self._build_model_inputs()

    def _compute_defense_density(self) -> tuple[np.ndarray, np.ndarray]:
        def_count = np.zeros(self.M, dtype=np.float64)
        def_strength = np.zeros(self.M, dtype=np.float64)
        if self.K == 0:
            return def_count, def_strength
        d_km = np.linalg.norm(
            self.scenario.def_pos[:, None, :] - self.scenario.hvt_pos[None, :, :], axis=-1
        )
        nearest = np.argmin(d_km, axis=-1)
        for k in range(self.K):
            j = int(nearest[k])
            dist = d_km[k, j]
            prox = float(np.exp(-dist / self.cfg.def_radius_m))
            fuel_w = float(np.clip(self.scenario.def_fuel[k] / 25.0, 0.5, 1.5))
            if dist <= 2.5 * self.cfg.def_radius_m:
                def_count[j] += 1.0
            def_strength[j] += prox * fuel_w
        return def_count, def_strength

    def _build_model_inputs(self) -> dict[str, np.ndarray]:
        """Build rich, scale-normalized tensors for OrbitalFormer."""
        sc = self.scenario
        N, M, K = self.N, self.M, self.K

        # Center positions around theater centroid for translation invariance
        all_pos = np.vstack([sc.red_pos, sc.hvt_pos])
        centroid = all_pos.mean(axis=0, keepdims=True)
        pos_scale = 2000.0

        # 1. Red spacecraft tokens: (N, 10)
        red_p = (sc.red_pos - centroid) / pos_scale
        red_v = sc.red_vel / 2.0
        red_f = (sc.red_fuel / 30.0)[:, None]
        red_reach = self.reachable.mean(axis=1, keepdims=True)
        red_min_t = np.clip(np.min(self.T_eff_norm, axis=1, keepdims=True), 0.0, 3.0)
        red_min_c = np.clip(np.min(self.indiv_cost, axis=1, keepdims=True), -1.0, 5.0)
        red_feats = np.concatenate(
            [red_p, red_v, red_f, red_reach, red_min_t, red_min_c], axis=-1
        ).astype(np.float32)

        # 2. HVT tokens: (M, 10)
        hvt_p = (sc.hvt_pos - centroid) / pos_scale
        hvt_v = sc.hvt_vel / 2.0
        hvt_f = (sc.hvt_fuel / 30.0)[:, None]
        hvt_val = sc.hvt_value[:, None]
        hvt_dc = (self.def_count / 4.0)[:, None]
        hvt_ds = (self.def_strength / 4.0)[:, None]
        hvt_feats = np.concatenate(
            [hvt_p, hvt_v, hvt_f, hvt_val, hvt_dc, hvt_ds], axis=-1
        ).astype(np.float32)

        # 3. Defender tokens: (K, 7) and HVT-Defender relative distance bias: (M, K)
        if K > 0:
            def_p = (sc.def_pos - centroid) / pos_scale
            def_v = sc.def_vel / 2.0
            def_f = (sc.def_fuel / 30.0)[:, None]
            def_feats = np.concatenate([def_p, def_v, def_f], axis=-1).astype(np.float32)
            hd_dist = np.linalg.norm(
                sc.hvt_pos[:, None, :] - sc.def_pos[None, :, :], axis=-1
            )
            hd_bias = np.exp(-hd_dist / self.cfg.def_radius_m).astype(np.float32)
        else:
            def_feats = np.zeros((1, 7), dtype=np.float32)
            hd_bias = np.zeros((M, 1), dtype=np.float32)

        # 4. Pairwise Red-HVT orbital physics tensor: (N, M, 8)
        pair_feats = np.zeros((N, M, 8), dtype=np.float32)
        pair_feats[:, :, 0] = self.reachable.astype(np.float32)
        pair_feats[:, :, 1] = np.clip(self.T_eff_norm, 0.0, 3.0)
        pair_feats[:, :, 2] = np.clip(
            np.where(self.reachable, self.dv_min / np.maximum(sc.red_fuel[:, None], 1e-6), 1.5),
            0.0,
            2.0,
        )
        pair_feats[:, :, 3] = np.tanh(self.closing_speed / 1.0)
        pair_feats[:, :, 4] = self.heading_align
        pair_feats[:, :, 5] = np.exp(-self.rel_dist / 2500.0)
        pair_feats[:, :, 6] = np.clip(self.indiv_cost / 3.0, -1.0, 2.5)
        # First-join standalone net value for quick physical calibration
        first_rew = self.R_table[:, 1][None, :]
        pair_feats[:, :, 7] = np.clip((first_rew - self.indiv_cost) / 3.0, -2.0, 2.0)

        # 5. Pairwise Red-Red geometry tensor: (N, N, 2)
        rr_dist = np.linalg.norm(sc.red_pos[:, None, :] - sc.red_pos[None, :, :], axis=-1)
        rr_dv = np.linalg.norm(sc.red_vel[:, None, :] - sc.red_vel[None, :, :], axis=-1)
        rr_feats = np.stack(
            [np.exp(-rr_dist / 1500.0), np.exp(-rr_dv / 1.5)], axis=-1
        ).astype(np.float32)

        return {
            "red_feats": red_feats,       # (N, 10)
            "hvt_feats": hvt_feats,       # (M, 10)
            "def_feats": def_feats,       # (K, 7)
            "hd_bias": hd_bias,           # (M, K)
            "pair_feats": pair_feats,     # (N, M, 8)
            "rr_feats": rr_feats,         # (N, N, 2)
            "t_eff_norm": self.T_eff_norm.astype(np.float32),  # (N, M)
            "valid_mask": self.valid_mask.astype(np.bool_),    # (N, M)
            "def_strength": self.def_strength.astype(np.float32),  # (M,)
            "hvt_value": sc.hvt_value.astype(np.float32),          # (M,)
        }

    def get_model_inputs(self) -> dict[str, np.ndarray]:
        return self._model_inputs

    def coalition_value(self, j: int, members: np.ndarray) -> float:
        k = len(members)
        if k == 0:
            return 0.0
        rew = float(self.R_table[j, k])
        cost = float(np.sum(self.indiv_cost[members, j]))
        sync = self.cfg.lambda_sync * float(np.std(self.T_eff_norm[members, j])) if k >= 2 else 0.0
        return rew - cost - sync

    def potential(self, assignment: np.ndarray) -> float:
        total = 0.0
        for j in range(self.M):
            members = np.where(assignment == j)[0]
            if len(members) > 0:
                total += self.coalition_value(j, members)
        return float(total)

    def potential_batch(self, assignments: np.ndarray) -> np.ndarray:
        """Vectorized potential evaluation for a batch of G assignments of shape (G, N)."""
        G, N = assignments.shape
        M = self.M
        # One-hot: (G, N, M)
        oh = np.zeros((G, N, M), dtype=np.float64)
        oh[np.arange(G)[:, None], np.arange(N)[None, :], assignments] = 1.0

        counts = oh.sum(axis=1).astype(np.int64)  # (G, M)
        # Task rewards: R_table[j, counts[g, j]]
        rews = self.R_table[np.arange(M)[None, :], counts].sum(axis=1)  # (G,)
        # Individual costs
        costs = np.sum(oh * self.indiv_cost[None, :, :], axis=(1, 2))  # (G,)

        # Sync penalty: std of T_eff_norm within each (g, j) coalition
        cnt_f = np.maximum(counts.astype(np.float64), 1.0)
        t_sum = np.sum(oh * self.T_eff_norm[None, :, :], axis=1)        # (G, M)
        t_sq = np.sum(oh * (self.T_eff_norm[None, :, :] ** 2), axis=1)  # (G, M)
        mean_t = t_sum / cnt_f
        var_t = np.maximum(t_sq / cnt_f - mean_t ** 2, 0.0)
        std_t = np.where(counts >= 2, np.sqrt(var_t), 0.0)
        sync_pen = self.cfg.lambda_sync * np.sum(std_t, axis=1)         # (G,)

        return rews - costs - sync_pen

    def switch_gain(self, assignment: np.ndarray, agent_i: int, new_j: int) -> float:
        old_j = int(assignment[agent_i])
        if old_j == new_j:
            return 0.0
        old_m = np.where(assignment == old_j)[0]
        old_m_after = old_m[old_m != agent_i]
        d_old = self.coalition_value(old_j, old_m_after) - self.coalition_value(old_j, old_m)
        new_m = np.where(assignment == new_j)[0]
        new_m_after = np.append(new_m, agent_i)
        d_new = self.coalition_value(new_j, new_m_after) - self.coalition_value(new_j, new_m)
        return float(d_old + d_new)

    def nash_metrics(self, assignment: np.ndarray, tol: float = 1e-6) -> dict[str, float]:
        stable = 0
        for i in range(self.N):
            is_st = True
            for j in range(self.M):
                if self.valid_mask[i, j] and j != int(assignment[i]):
                    if self.switch_gain(assignment, i, j) > tol:
                        is_st = False
                        break
            if is_st:
                stable += 1
        return {
            "ns_rate": float(stable / max(self.N, 1)),
            "is_exact_ne": float(stable == self.N),
        }
