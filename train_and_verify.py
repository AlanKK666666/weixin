"""Upgraded PI-GRPO training + Cross-Fidelity (Two-Body+J2) & Dynamic Node-Count Verification.

Run:
    python3 -m orbital_former_10v10.train_and_verify
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .baselines import (
    da_multistart_oracle,
    da_single_start,
    greedy_marginal,
    nash_polish,
    random_valid,
    simulated_annealing,
)
from .dynamics import CWConfig, NonlinearTwoBodyJ2Solver, OrbitalCWSolver
from .orbital_former import OrbitalFormer
from .potential_game import GameConfig, OrbitalPotentialGame
from .scenarios import (
    Scenario10v10,
    export_public_frame_json,
    generate_10v10_scenario,
    load_song_10v10,
)


def to_torch_inputs(raw: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device) for k, v in raw.items()}


def soft_potential_torch(probs: torch.Tensor, game: OrbitalPotentialGame, device: torch.device) -> torch.Tensor:
    soft_n = probs.sum(dim=0)
    d_j = torch.from_numpy(game.def_strength.astype(np.float32)).to(device)
    val_j = torch.from_numpy(game.scenario.hvt_value.astype(np.float32)).to(device)
    scale = game.cfg.r_base * val_j * (1.0 + game.cfg.alpha_def * d_j)
    rew = (scale * torch.log2(1.0 + soft_n / (1.0 + 0.5 * d_j))).sum()

    indiv_c = torch.from_numpy(game.indiv_cost.astype(np.float32)).to(device)
    cost = (probs * indiv_c).sum()

    t_norm = torch.from_numpy(game.T_eff_norm.astype(np.float32)).to(device)
    denom = soft_n.clamp(min=1e-4)
    mean_t = (probs * t_norm).sum(dim=0) / denom
    var_t = (probs * (t_norm - mean_t.unsqueeze(0)) ** 2).sum(dim=0) / denom
    gate = torch.sigmoid(4.0 * (soft_n - 1.25))
    sync = game.cfg.lambda_sync * (gate * torch.sqrt(var_t + 1e-6)).sum()
    return rew - cost - sync


def train_pi_grpo(
    model: OrbitalFormer,
    train_games: list[OrbitalPotentialGame],
    oracle_phis: list[float],
    device: torch.device,
    epochs: int = 6,
    group_size: int = 24,
    lr: float = 1.8e-3,
    ent_coef: float = 0.02,
    seed: int = 42,
    label: str = "OrbitalFormer",
) -> dict[str, list[float]]:
    py_rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(train_games)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=lr * 0.08
    )

    step_ratios, step_best_ratios = [], []
    indices = list(range(len(train_games)))
    t0 = time.perf_counter()
    global_step = 0

    for ep in range(epochs):
        py_rng.shuffle(indices)
        for idx in indices:
            global_step += 1
            game = train_games[idx]
            ref_phi = oracle_phis[idx]
            inp = to_torch_inputs(game.get_model_inputs(), device)

            model.train()
            logits = model(inp)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs=probs)
            actions = dist.sample((group_size,))
            phis = game.potential_batch(actions.cpu().numpy())

            mean_phi = float(phis.mean())
            std_phi = float(phis.std())
            adv = torch.from_numpy(((phis - mean_phi) / (std_phi + 1e-6)).astype(np.float32)).to(device)
            joint_logp = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().mean()

            soft_phi = soft_potential_torch(probs, game, device)
            ent_w = ent_coef * (1.0 - 0.7 * (global_step / total_steps))
            loss = (
                0.45 * (-(adv * joint_logp).mean())
                + 2.5 * (-soft_phi / max(abs(ref_phi), 1.0))
                - ent_w * entropy
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            step_ratios.append(mean_phi / max(abs(ref_phi), 1e-6))
            step_best_ratios.append(float(phis.max()) / max(abs(ref_phi), 1e-6))

        print(
            f"[{label}] epoch {ep+1}/{epochs} | mean={np.mean(step_ratios[-120:])*100:.2f}% | "
            f"best24={np.mean(step_best_ratios[-120:])*100:.2f}% | {time.perf_counter()-t0:.1f}s"
        )
    return {"step_ratios": step_ratios, "step_best_ratios": step_best_ratios}


@torch.no_grad()
def infer_orbital_former(
    model: OrbitalFormer,
    game: OrbitalPotentialGame,
    device: torch.device,
    num_samples: int = 16,
    temperature: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    inp = to_torch_inputs(game.get_model_inputs(), device)
    logits = model(inp)
    greedy_a = torch.argmax(logits, dim=-1).cpu().numpy()
    if num_samples <= 1:
        return greedy_a, greedy_a.copy()
    probs = F.softmax(logits / temperature, dim=-1)
    samples = torch.distributions.Categorical(probs=probs).sample((num_samples - 1,)).cpu().numpy()
    cands = np.vstack([greedy_a[None, :], samples])
    best_a = cands[int(np.argmax(game.potential_batch(cands)))]
    return greedy_a, best_a


def evaluate_suite(
    games: list[OrbitalPotentialGame],
    model: OrbitalFormer,
    device: torch.device,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    methods = [
        "OrbitalFormer-Best16",
        "OrbitalFormer-Best16+Polish",
        "DA-Best5 (Oracle)",
        "DA (Single-Start)",
        "Simulated Annealing",
        "Greedy",
    ]
    rec = {m: {"phi": [], "ns": [], "ne": [], "ms": []} for m in methods}

    for g in games:
        t0 = time.perf_counter()
        _, a_b16 = infer_orbital_former(model, g, device, num_samples=16)
        ms_b16 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_pol, _ = nash_polish(g, a_b16, max_passes=3, allow_swaps=True)
        ms_pol = ms_b16 + (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_ora = da_multistart_oracle(g, rng, restarts=5)
        ms_ora = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_da = da_single_start(g, rng)
        ms_da = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_sa = simulated_annealing(g, rng, steps=250)
        ms_sa = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_gr = greedy_marginal(g)
        ms_gr = (time.perf_counter() - t0) * 1000.0

        for name, a, ms in [
            ("OrbitalFormer-Best16", a_b16, ms_b16),
            ("OrbitalFormer-Best16+Polish", a_pol, ms_pol),
            ("DA-Best5 (Oracle)", a_ora, ms_ora),
            ("DA (Single-Start)", a_da, ms_da),
            ("Simulated Annealing", a_sa, ms_sa),
            ("Greedy", a_gr, ms_gr),
        ]:
            nm = g.nash_metrics(a)
            rec[name]["phi"].append(g.potential(a))
            rec[name]["ns"].append(nm["ns_rate"])
            rec[name]["ne"].append(nm["is_exact_ne"])
            rec[name]["ms"].append(ms)

    ora_mean = float(np.mean(rec["DA-Best5 (Oracle)"]["phi"]))
    return {
        m: {
            "mean_phi": round(float(np.mean(rec[m]["phi"])), 4),
            "opt_ratio_pct": round(100.0 * float(np.mean(rec[m]["phi"])) / max(abs(ora_mean), 1e-6), 2),
            "ns_rate_pct": round(100.0 * float(np.mean(rec[m]["ns"])), 2),
            "exact_ne_pct": round(100.0 * float(np.mean(rec[m]["ne"])), 2),
            "mean_time_ms": round(float(np.mean(rec[m]["ms"])), 3),
        }
        for m in methods
    }


def plot_upgrade_summary(
    out_dir: Path,
    cw_10v10: dict,
    j2_intercept: dict,
    j2_rendezvous: dict,
    dyn_7v10: dict,
    dyn_18v18: dict,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=160)

    # Panel A: Cross-Fidelity Transfer (CW Trained -> Two-Body+J2 Intercept & Rendezvous)
    ax = axes[0]
    regimes = ["10v10 CW\n(In-Dist)", "10v10 TwoBody+J2\n(Intercept, Zero-Shot)", "10v10 TwoBody+J2\n(Rendezvous dv1+dv2)"]
    data_list = [cw_10v10, j2_intercept, j2_rendezvous]
    x = np.arange(len(regimes))
    w = 0.2
    for idx, (m, col) in enumerate([
        ("OrbitalFormer-Best16", "#0072B2"),
        ("OrbitalFormer-Best16+Polish", "#009E73"),
        ("Simulated Annealing", "#E69F00"),
        ("Greedy", "#CC79A7"),
    ]):
        vals = [d[m]["opt_ratio_pct"] for d in data_list]
        ax.bar(x + (idx - 1.5) * w, vals, w, label=m, color=col)
    ax.axhline(100.0, color="black", ls=":", lw=1.2, label="DA-Best5 Oracle (100%)")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylim(95.0, 100.6)
    ax.set_ylabel("Optimality Ratio vs Oracle (%)")
    ax.set_title("Cross-Fidelity Transfer: CW-Trained -> Nonlinear Two-Body + J2", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="lower left")

    # Panel B: Dynamic Node-Count Zero-Shot Generalization (7v10 Attrition & 18v18 Scale-Up)
    ax = axes[1]
    scales = ["7v10 Attrition\n(Zero-Shot, M=3)", "10v10 Nominal\n(In-Dist, M=2..5)", "18v18 Scale-Up\n(Zero-Shot, M=5)"]
    s_list = [dyn_7v10, cw_10v10, dyn_18v18]
    xs = np.arange(len(scales))
    for idx, (m, col) in enumerate([
        ("OrbitalFormer-Best16", "#0072B2"),
        ("OrbitalFormer-Best16+Polish", "#009E73"),
        ("DA (Single-Start)", "#D55E00"),
        ("Greedy", "#CC79A7"),
    ]):
        vals = [d[m]["opt_ratio_pct"] for d in s_list]
        ax.bar(xs + (idx - 1.5) * w, vals, w, label=m, color=col)
    ax.axhline(100.0, color="black", ls=":", lw=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(scales)
    ax.set_ylim(95.0, 100.6)
    ax.set_ylabel("Optimality Ratio vs Oracle (%)")
    ax.set_title("Dynamic Node-Count Zero-Shot Generalization (No Retraining)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_cross_fidelity_and_dynamic_scale.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cpu")

    pkg_dir = Path(__file__).resolve().parent
    out_dir = pkg_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    cw_intercept_solver = OrbitalCWSolver(CWConfig(include_arrival_dv=False, fuel_safety_margin=0.05))
    cw_eval_solver = OrbitalCWSolver(CWConfig(include_arrival_dv=False, fuel_safety_margin=0.0))
    j2_intercept_solver = NonlinearTwoBodyJ2Solver(CWConfig(include_arrival_dv=False, fuel_safety_margin=0.0))
    j2_rendezvous_solver = NonlinearTwoBodyJ2Solver(CWConfig(include_arrival_dv=True, fuel_safety_margin=0.0))
    game_cfg = GameConfig()

    print("=== 1. Generating 10v10 Training Games (CW + Physical Domain Randomization) ===")
    tr_rng = np.random.default_rng(100)
    dr_rng = np.random.default_rng(777)
    num_train = 320
    train_games, oracle_phis = [], []
    for k in range(num_train):
        sc = generate_10v10_scenario(tr_rng, m_choices=(2, 3, 4, 5), name=f"tr_{k}")
        g = OrbitalPotentialGame(sc, solver=cw_intercept_solver, config=game_cfg, domain_rand_rng=dr_rng)
        a_ora = da_multistart_oracle(g, tr_rng, restarts=3)
        train_games.append(g)
        oracle_phis.append(g.potential(a_ora))

    print("\n=== 2. Training Dynamic-Scale OrbitalFormer via PI-GRPO ===")
    model = OrbitalFormer(d_model=64, n_heads=4, num_encoder_layers=2, num_refine_steps=2).to(device)
    train_pi_grpo(model, train_games, oracle_phis, device=device, epochs=6, group_size=24, lr=1.8e-3)
    torch.save(model.state_dict(), out_dir / "orbital_former_v2_dynamic.pt")

    print("\n=== 3. Suite A: 100 Unseen 10v10 CW Scenarios (M in {2,3,4,5}) ===")
    te_rng = np.random.default_rng(999)
    cw_10v10_games = [
        OrbitalPotentialGame(
            generate_10v10_scenario(te_rng, n_hvt=m, name=f"cw_M{m}_{k}"),
            solver=cw_eval_solver,
            config=game_cfg,
        )
        for m in (2, 3, 4, 5)
        for k in range(25)
    ]
    res_cw = evaluate_suite(cw_10v10_games, model, device)
    print(json.dumps({"cw_10v10_100cases": res_cw}, indent=2))

    print("\n=== 4. Suite B: Cross-Fidelity Verification (CW-Trained -> Nonlinear Two-Body + J2) ===")
    j2_rng = np.random.default_rng(3030)
    j2_scenarios = [generate_10v10_scenario(j2_rng, m_choices=(2, 3, 4, 5), name=f"j2_{k}") for k in range(16)]
    t0 = time.perf_counter()
    j2_int_games = [OrbitalPotentialGame(sc, solver=j2_intercept_solver, config=game_cfg) for sc in j2_scenarios]
    j2_rdv_games = [OrbitalPotentialGame(sc, solver=j2_rendezvous_solver, config=game_cfg) for sc in j2_scenarios]
    # Measure CW vs Two-Body+J2 dv discrepancy on the same 16 scenarios
    rel_dv_errs = []
    for sc, gj2 in zip(j2_scenarios, j2_int_games):
        gcw = OrbitalPotentialGame(sc, solver=cw_eval_solver, config=game_cfg)
        both = gcw.reachable & gj2.reachable
        if both.any():
            err = np.abs(gj2.dv_min[both] - gcw.dv_min[both]) / np.maximum(gj2.dv_min[both], 1e-4)
            rel_dv_errs.extend(err.tolist())
    mean_dv_err_pct = float(np.mean(rel_dv_errs)) * 100.0 if rel_dv_errs else 0.0
    print(f"Built 16 Nonlinear TwoBody+J2 (Intercept & Rendezvous) games in {time.perf_counter()-t0:.2f}s | Mean CW vs J2 dv diff = {mean_dv_err_pct:.3f}%")

    res_j2_int = evaluate_suite(j2_int_games, model, device)
    res_j2_rdv = evaluate_suite(j2_rdv_games, model, device)
    print(json.dumps({"two_body_j2_intercept": res_j2_int, "two_body_j2_rendezvous": res_j2_rdv}, indent=2))

    print("\n=== 5. Suite C: Dynamic Node-Count Zero-Shot (7v10 Attrition & 18v18 Scale-Up) ===")
    dyn_rng = np.random.default_rng(4040)
    games_7v10 = [
        OrbitalPotentialGame(
            generate_10v10_scenario(dyn_rng, n_hvt=3, n_red=7, n_blue_total=10, name=f"attr7v10_{k}"),
            solver=cw_eval_solver,
            config=game_cfg,
        )
        for k in range(25)
    ]
    games_18v18 = [
        OrbitalPotentialGame(
            generate_10v10_scenario(dyn_rng, n_hvt=5, n_red=18, n_blue_total=18, name=f"scale18v18_{k}"),
            solver=cw_eval_solver,
            config=game_cfg,
        )
        for k in range(20)
    ]
    res_7v10 = evaluate_suite(games_7v10, model, device)
    res_18v18 = evaluate_suite(games_18v18, model, device)
    print(json.dumps({"zero_shot_7v10": res_7v10, "zero_shot_18v18": res_18v18}, indent=2))

    print("\n=== 6. Suite D: Song 10v10 Unified Global Theater under Nonlinear Two-Body + J2 ===")
    song_dir = Path("/tmp/uav_proj/uav_task_allocation/红方多层次行为与轨迹生成_当前使用版/项目文件/orbital_game/scenarios")
    song_j2_report = None
    if song_dir.exists():
        song_sc = load_song_10v10(song_dir, separate_subscenes=True)
        sg_j2 = OrbitalPotentialGame(song_sc, solver=j2_intercept_solver, config=game_cfg)
        _, a_b16 = infer_orbital_former(model, sg_j2, device, num_samples=16)
        a_pol, moves = nash_polish(sg_j2, a_b16, max_passes=3, allow_swaps=True)
        a_ora = da_multistart_oracle(sg_j2, np.random.default_rng(7), restarts=5)
        frame_json = export_public_frame_json(song_sc, a_pol)
        (out_dir / "song_10v10_j2_grouping.json").write_text(
            json.dumps(frame_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        song_j2_report = {
            "best16_phi": round(sg_j2.potential(a_b16), 4),
            "best16_ns_pct": round(100.0 * sg_j2.nash_metrics(a_b16)["ns_rate"], 2),
            "polish_phi": round(sg_j2.potential(a_pol), 4),
            "polish_moves": moves,
            "oracle_phi": round(sg_j2.potential(a_ora), 4),
            "groups": frame_json["groups"],
        }
        print(json.dumps(song_j2_report, indent=2, ensure_ascii=False))

    summary = {
        "mean_cw_vs_j2_dv_diff_pct": round(mean_dv_err_pct, 4),
        "cw_10v10_100cases": res_cw,
        "two_body_j2_intercept": res_j2_int,
        "two_body_j2_rendezvous": res_j2_rdv,
        "zero_shot_7v10_attrition": res_7v10,
        "zero_shot_18v18_scaleup": res_18v18,
        "song_10v10_j2_global": song_j2_report,
    }
    (out_dir / "verify_v2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_upgrade_summary(out_dir, res_cw, res_j2_int, res_j2_rdv, res_7v10, res_18v18)
    print(f"\nAll v2 verification outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
