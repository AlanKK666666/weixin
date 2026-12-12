"""GRPO (Group-Relative Policy Optimization) training & 10v10 comprehensive verification.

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
from .dynamics import CWConfig, OrbitalCWSolver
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
    """Exact differentiable continuous relaxation of the 10v10 Orbital Potential Phi(P)."""
    soft_n = probs.sum(dim=0)  # (M,)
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
    # Smooth gate turning on sync penalty when expected coalition size > 1
    gate = torch.sigmoid(4.0 * (soft_n - 1.25))
    sync = game.cfg.lambda_sync * (gate * torch.sqrt(var_t + 1e-6)).sum()
    return rew - cost - sync


def train_grpo(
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
    """Train OrbitalFormer via Group-Relative Policy Optimization (GRPO / SCST)."""
    py_rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(train_games)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=lr * 0.08
    )

    step_ratios: list[float] = []
    step_best_ratios: list[float] = []
    step_entropies: list[float] = []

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
            logits = model(inp)  # (10, M)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()

            # Sample G joint 10v10 allocations in parallel
            dist = torch.distributions.Categorical(probs=probs)
            actions = dist.sample((group_size,))  # (G, 10)
            act_np = actions.cpu().numpy()

            # Vectorized exact potential evaluation for all G samples
            phis = game.potential_batch(act_np)  # (G,)
            mean_phi = float(phis.mean())
            std_phi = float(phis.std())
            adv = (phis - mean_phi) / (std_phi + 1e-6)
            adv_t = torch.from_numpy(adv.astype(np.float32)).to(device)

            # Log-prob of each joint allocation: sum over 10 red satellites
            joint_logp = dist.log_prob(actions).sum(dim=-1)  # (G,)
            entropy = dist.entropy().mean()

            # Hybrid PI-GRPO loss: exact differentiable soft potential + discrete GRPO + entropy
            soft_phi = soft_potential_torch(probs, game, device)
            ent_w = ent_coef * (1.0 - 0.7 * (global_step / total_steps))
            grpo_loss = -(adv_t * joint_logp).mean()
            phys_loss = -soft_phi / max(abs(ref_phi), 1.0)
            loss = 0.45 * grpo_loss + 2.5 * phys_loss - ent_w * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            step_ratios.append(mean_phi / max(abs(ref_phi), 1e-6))
            step_best_ratios.append(float(phis.max()) / max(abs(ref_phi), 1e-6))
            step_entropies.append(float(entropy.item()))

        recent_m = float(np.mean(step_ratios[-120:])) * 100.0
        recent_b = float(np.mean(step_best_ratios[-120:])) * 100.0
        print(
            f"[{label}] epoch {ep+1}/{epochs} | mean_sample={recent_m:.2f}% | "
            f"best_of_{group_size}={recent_b:.2f}% (vs Oracle) | "
            f"ent={np.mean(step_entropies[-120:]):.3f} | {time.perf_counter()-t0:.1f}s"
        )

    return {
        "step_ratios": step_ratios,
        "step_best_ratios": step_best_ratios,
        "step_entropies": step_entropies,
    }


@torch.no_grad()
def infer_orbital_former(
    model: OrbitalFormer,
    game: OrbitalPotentialGame,
    device: torch.device,
    num_samples: int = 16,
    temperature: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (greedy_assignment, best_of_K_assignment) from a single forward pass."""
    model.eval()
    inp = to_torch_inputs(game.get_model_inputs(), device)
    logits = model(inp)  # (10, M)
    greedy_a = torch.argmax(logits, dim=-1).cpu().numpy()

    if num_samples <= 1:
        return greedy_a, greedy_a.copy()

    scaled_probs = F.softmax(logits / temperature, dim=-1)
    dist = torch.distributions.Categorical(probs=scaled_probs)
    samples = dist.sample((num_samples - 1,)).cpu().numpy()  # (K-1, 10)
    cands = np.vstack([greedy_a[None, :], samples])         # (K, 10)
    phis = game.potential_batch(cands)
    best_a = cands[int(np.argmax(phis))]
    return greedy_a, best_a


def evaluate_10v10_suite(
    games: list[OrbitalPotentialGame],
    full_model: OrbitalFormer,
    noref_model: OrbitalFormer,
    device: torch.device,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    methods = [
        "OrbitalFormer-Greedy",
        "OrbitalFormer-Best16",
        "OrbitalFormer-Best16+Polish",
        "OrbitalFormer (No-Refine)",
        "DA-Best5 (Oracle)",
        "DA (Single-Start)",
        "Simulated Annealing",
        "Greedy",
        "Random",
    ]
    rec = {m: {"phi": [], "ns": [], "ne": [], "ms": []} for m in methods}

    for g in games:
        # 1. OrbitalFormer Greedy & Best16 (single forward pass)
        t0 = time.perf_counter()
        a_gr, a_b16 = infer_orbital_former(full_model, g, device, num_samples=16)
        ms_b16 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_gr_only, _ = infer_orbital_former(full_model, g, device, num_samples=1)
        ms_gr = (time.perf_counter() - t0) * 1000.0

        # 2. Best16 + 1-pass Polish
        t0 = time.perf_counter()
        a_pol, _ = nash_polish(g, a_b16, max_passes=3, allow_swaps=True)
        ms_pol = ms_b16 + (time.perf_counter() - t0) * 1000.0

        # 3. Ablation: OrbitalFormer without Soft-Coalition Refinement
        t0 = time.perf_counter()
        _, a_nr = infer_orbital_former(noref_model, g, device, num_samples=16)
        ms_nr = (time.perf_counter() - t0) * 1000.0

        # 4. Classical Baselines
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
        a_gre = greedy_marginal(g)
        ms_gre = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_rnd = random_valid(g, rng)
        ms_rnd = (time.perf_counter() - t0) * 1000.0

        for name, assign, dt_ms in [
            ("OrbitalFormer-Greedy", a_gr_only, ms_gr),
            ("OrbitalFormer-Best16", a_b16, ms_b16),
            ("OrbitalFormer-Best16+Polish", a_pol, ms_pol),
            ("OrbitalFormer (No-Refine)", a_nr, ms_nr),
            ("DA-Best5 (Oracle)", a_ora, ms_ora),
            ("DA (Single-Start)", a_da, ms_da),
            ("Simulated Annealing", a_sa, ms_sa),
            ("Greedy", a_gre, ms_gre),
            ("Random", a_rnd, ms_rnd),
        ]:
            nm = g.nash_metrics(assign)
            rec[name]["phi"].append(g.potential(assign))
            rec[name]["ns"].append(nm["ns_rate"])
            rec[name]["ne"].append(nm["is_exact_ne"])
            rec[name]["ms"].append(dt_ms)

    ora_mean = float(np.mean(rec["DA-Best5 (Oracle)"]["phi"]))
    summary: dict[str, dict[str, float]] = {}
    for m in methods:
        mp = float(np.mean(rec[m]["phi"]))
        summary[m] = {
            "mean_phi": round(mp, 4),
            "opt_ratio_pct": round(100.0 * mp / max(abs(ora_mean), 1e-6), 2),
            "ns_rate_pct": round(100.0 * float(np.mean(rec[m]["ns"])), 2),
            "exact_ne_pct": round(100.0 * float(np.mean(rec[m]["ne"])), 2),
            "mean_time_ms": round(float(np.mean(rec[m]["ms"])), 3),
        }
    return summary


def plot_verification_figures(
    out_dir: Path,
    hist_full: dict[str, list[float]],
    hist_noref: dict[str, list[float]],
    by_m: dict[int, dict[str, dict[str, float]]],
    overall: dict[str, dict[str, float]],
    song_global: Scenario10v10 | None,
    song_assign: np.ndarray | None,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    # --- Figure 1: GRPO Convergence & 10v10 Tactical Regimes Benchmark ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

    def smooth(x, w=35):
        arr = np.asarray(x, dtype=float)
        return np.convolve(arr, np.ones(w) / w, mode="valid") if len(arr) >= w else arr

    ax = axes[0]
    sf_m = smooth(hist_full["step_ratios"]) * 100.0
    sf_b = smooth(hist_full["step_best_ratios"]) * 100.0
    sn_m = smooth(hist_noref["step_ratios"]) * 100.0
    ax.plot(sf_b, label="OrbitalFormer Best-of-24", lw=2.2, color="#0072B2")
    ax.plot(sf_m, label="OrbitalFormer Mean Sample", lw=1.9, color="#56B4E9")
    ax.plot(sn_m, label="No-Refine Ablation (Mean)", lw=1.7, color="#E69F00", ls="--")
    ax.axhline(100.0, color="#009E73", ls=":", lw=1.5, label="DA-Best5 Oracle (100%)")
    ax.set_title("GRPO Training Curve (10v10, M in {2,3,4,5})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Optimality Ratio vs Oracle (%)")
    ax.set_ylim(88, 102)
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel B: Optimality Ratio across M=2,3,4,5
    ax = axes[1]
    ms = sorted(by_m.keys())
    x = np.arange(len(ms))
    w = 0.17
    show_m = [
        ("OrbitalFormer-Greedy", "#56B4E9"),
        ("OrbitalFormer-Best16", "#0072B2"),
        ("OrbitalFormer-Best16+Polish", "#009E73"),
        ("Simulated Annealing", "#E69F00"),
        ("Greedy", "#CC79A7"),
    ]
    for idx, (m_name, col) in enumerate(show_m):
        vals = [by_m[m][m_name]["opt_ratio_pct"] for m in ms]
        ax.bar(x + (idx - 2.0) * w, vals, w, label=m_name, color=col)
    ax.axhline(100.0, color="black", ls=":", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"M={m} HVTs\n({10-m} Def)" for m in ms])
    ax.set_ylim(95.0, 100.8)
    ax.set_title("10v10 Optimality Ratio vs Oracle (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ratio vs DA-Best5 Oracle (%)")
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel C: Speed vs Quality Pareto scatter
    ax = axes[2]
    pareto_items = [
        ("OrbitalFormer-Greedy", "#56B4E9", "o"),
        ("OrbitalFormer-Best16", "#0072B2", "D"),
        ("OrbitalFormer-Best16+Polish", "#009E73", "*"),
        ("DA (Single-Start)", "#D55E00", "s"),
        ("DA-Best5 (Oracle)", "#222222", "P"),
        ("Simulated Annealing", "#E69F00", "^"),
        ("Greedy", "#CC79A7", "v"),
    ]
    for m_name, col, mk in pareto_items:
        t_ms = overall[m_name]["mean_time_ms"]
        opt = overall[m_name]["opt_ratio_pct"]
        sz = 180 if mk == "*" else 95
        ax.scatter([t_ms], [opt], c=[col], marker=mk, s=sz, edgecolors="black", zorder=4, label=m_name)
    ax.set_xscale("log")
    ax.set_ylim(96.5, 100.4)
    ax.set_title("10v10 Quality vs Inference Speed (Log Time)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean Inference Time per 10v10 Scenario (ms, log)")
    ax.set_ylabel("Optimality Ratio vs Oracle (%)")
    ax.legend(fontsize=7.6, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_orbitalformer_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Song 10v10 Unified Global Theater Grouping ---
    if song_global is not None and song_assign is not None:
        fig, ax = plt.subplots(1, 1, figsize=(8.2, 5.2), dpi=160)
        colors = ["#e41a1c", "#377eb8", "#4daf4a"]
        ax.scatter(
            song_global.def_pos[:, 1],
            song_global.def_pos[:, 0],
            marker="s",
            s=65,
            c="#555555",
            alpha=0.8,
            label="Blue Defenders (B01-B07)",
            zorder=3,
        )
        for j, hid in enumerate(song_global.hvt_ids):
            col = colors[j % len(colors)]
            hy, hx = song_global.hvt_pos[j, 1], song_global.hvt_pos[j, 0]
            ax.scatter([hy], [hx], marker="*", s=280, c=[col], edgecolors="black", zorder=5)
            ax.annotate(hid, (hy, hx), xytext=(8, 6), textcoords="offset points", fontweight="bold", color=col)
            members = np.where(song_assign == j)[0]
            if len(members) > 0:
                ax.scatter(
                    song_global.red_pos[members, 1],
                    song_global.red_pos[members, 0],
                    marker="^",
                    s=105,
                    c=[col],
                    edgecolors="black",
                    zorder=4,
                    label=f"Group {hid} ({len(members)} reds)",
                )
                for mi in members:
                    ax.plot(
                        [song_global.red_pos[mi, 1], hy],
                        [song_global.red_pos[mi, 0], hx],
                        color=col,
                        ls="--",
                        alpha=0.6,
                        lw=1.3,
                        zorder=2,
                    )
                    ax.annotate(
                        song_global.red_ids[mi],
                        (song_global.red_pos[mi, 1], song_global.red_pos[mi, 0]),
                        xytext=(5, -10),
                        textcoords="offset points",
                        fontsize=8.5,
                    )
        ax.set_title("OrbitalFormer Zero-Shot Grouping on Unified 10v10 Global Theater (LVLH Y-X)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Along-Track y (m)")
        ax.set_ylabel("Radial x (m)")
        ax.legend(fontsize=8.5, loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_10v10_theater_grouping.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cpu")

    pkg_dir = Path(__file__).resolve().parent
    out_dir = pkg_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    solver = OrbitalCWSolver(CWConfig())
    game_cfg = GameConfig()

    print("=== 1. Generating 10v10 Orbital Training & Test Suites (M in {2,3,4,5}) ===")
    t0 = time.perf_counter()
    tr_rng = np.random.default_rng(100)
    num_train = 320
    train_games: list[OrbitalPotentialGame] = []
    oracle_phis: list[float] = []
    for k in range(num_train):
        sc = generate_10v10_scenario(tr_rng, m_choices=(2, 3, 4, 5), name=f"train10v10_{k}")
        g = OrbitalPotentialGame(sc, solver=solver, config=game_cfg)
        a_ora = da_multistart_oracle(g, tr_rng, restarts=3)
        train_games.append(g)
        oracle_phis.append(g.potential(a_ora))
    print(f"Prepared {num_train} 10v10 training games in {time.perf_counter()-t0:.2f}s")

    te_rng = np.random.default_rng(999)
    test_by_m: dict[int, list[OrbitalPotentialGame]] = {}
    for m in (2, 3, 4, 5):
        test_by_m[m] = [
            OrbitalPotentialGame(
                generate_10v10_scenario(te_rng, n_hvt=m, name=f"test_10v10_M{m}_{k}"),
                solver=solver,
                config=game_cfg,
            )
            for k in range(25)
        ]

    print("\n=== 2. Training OrbitalFormer (Full, Soft-Coalition Refinement R=2) ===")
    full_model = OrbitalFormer(d_model=64, n_heads=4, num_encoder_layers=2, num_refine_steps=2).to(device)
    hist_full = train_grpo(
        full_model, train_games, oracle_phis, device=device, epochs=6, group_size=24, lr=1.8e-3, label="OrbitalFormer"
    )
    torch.save(full_model.state_dict(), out_dir / "orbital_former_10v10.pt")

    print("\n=== 3. Training Ablation Model: OrbitalFormer (No Soft-Coalition Refinement, R=0) ===")
    noref_model = OrbitalFormer(d_model=64, n_heads=4, num_encoder_layers=2, num_refine_steps=0).to(device)
    hist_noref = train_grpo(
        noref_model, train_games, oracle_phis, device=device, epochs=6, group_size=24, lr=1.8e-3, label="No-Refine"
    )

    print("\n=== 4. Evaluating on 100 Unseen 10v10 Scenarios (25 each for M=2,3,4,5) ===")
    all_test = [g for m in (2, 3, 4, 5) for g in test_by_m[m]]
    overall = evaluate_10v10_suite(all_test, full_model, noref_model, device)
    by_m = {m: evaluate_10v10_suite(test_by_m[m], full_model, noref_model, device) for m in (2, 3, 4, 5)}
    print(json.dumps({"overall_100_cases": overall}, indent=2))

    print("\n=== 5. Zero-Shot Validation on Song 10v10 Midterm (Unified Global Theater) ===")
    song_dir = Path("/tmp/uav_proj/uav_task_allocation/红方多层次行为与轨迹生成_当前使用版/项目文件/orbital_game/scenarios")
    song_global = None
    song_assign = None
    song_report = None
    if song_dir.exists():
        song_global = load_song_10v10(song_dir, separate_subscenes=True)
        sg = OrbitalPotentialGame(song_global, solver=solver, config=game_cfg)
        a_gr, a_b16 = infer_orbital_former(full_model, sg, device, num_samples=16)
        a_pol, moves = nash_polish(sg, a_b16, max_passes=3, allow_swaps=True)
        a_ora = da_multistart_oracle(sg, np.random.default_rng(7), restarts=5)
        song_assign = a_pol

        frame_json = export_public_frame_json(song_global, a_pol)
        (out_dir / "song_10v10_global_grouping.json").write_text(
            json.dumps(frame_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        song_report = {
            "def_count_per_hvt": sg.def_count.tolist(),
            "orbitalformer_best16_phi": round(sg.potential(a_b16), 4),
            "orbitalformer_best16_ns_pct": round(100.0 * sg.nash_metrics(a_b16)["ns_rate"], 2),
            "orbitalformer_best16_groups": export_public_frame_json(song_global, a_b16)["groups"],
            "orbitalformer_polish_phi": round(sg.potential(a_pol), 4),
            "polish_moves": moves,
            "orbitalformer_polish_groups": frame_json["groups"],
            "oracle_phi": round(sg.potential(a_ora), 4),
            "oracle_groups": export_public_frame_json(song_global, a_ora)["groups"],
        }
        print(json.dumps(song_report, indent=2, ensure_ascii=False))

    payload = {
        "overall_100_cases": overall,
        "by_M": {str(k): v for k, v in by_m.items()},
        "song_10v10_global": song_report,
    }
    (out_dir / "verify_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_verification_figures(out_dir, hist_full, hist_noref, by_m, overall, song_global, song_assign)
    print(f"\nSaved all outputs & figures to: {out_dir}")


if __name__ == "__main__":
    main()
