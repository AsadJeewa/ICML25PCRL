import argparse
from utils.config import Config_minecart_OnPolicy, Config_reacher_OnPolicy, Config_dst_OnPolicy, Config_ftn_OnPolicy   # add Config_ftn_OnPolicy
from preco_save_results import save_results                                                                              # new import
from utils.train import train, train_reacher, compute_metrics
from utils.metrics import compute_all_controllability_metrics
from utils.test import test
from utils.plot import plot_rewards
from utils.env import env_agent_config, env_agent_config_reacher
import numpy as np
import sys
import os
import secrets
from pathlib import Path
import pandas as pd
from morl_baselines.common.pareto import filter_pareto_dominated
from morl_baselines.common.performance_indicators import hypervolume, sparsity, expected_utility

CONFIG_REGISTRY = {
    "minecart": Config_minecart_OnPolicy,
    "reacher": Config_reacher_OnPolicy,
    "dst": Config_dst_OnPolicy,
    "ftn": Config_ftn_OnPolicy,                 # new
}
TRAIN_REGISTRY = {
    "minecart": train,
    "dst": train,
    "reacher": train_reacher,
    "ftn": train,                               # new
}

ENV_REGISTRY = {
    "minecart": env_agent_config,
    "dst": env_agent_config,
    "reacher": env_agent_config_reacher,
    "ftn": env_agent_config,                    # new
}

ENV_IDS = {"dst": "deep-sea-treasure-v0", "minecart": "minecart-v0", "reacher": "mo-reacher-v5", "ftn": "fruit-tree-v0"}


def save_results(cfg, env_name, weights, returns, algo="preco", exp_note=""):
    env_id = ENV_IDS[env_name]
    W, R = np.asarray(weights, dtype=float), np.asarray(returns, dtype=float)
    num_obj = R.shape[1]
    os.makedirs(f"results/{env_id}", exist_ok=True)

    front = list(filter_pareto_dominated(R.tolist()))
    ctrl = compute_all_controllability_metrics(W, R)
    row = {
        "seed": cfg.seed,
        "hv": hypervolume(np.asarray(cfg.ref_point, dtype=float), front),
        "sparsity": sparsity(front),
        "eum": expected_utility(front, W),
        "cardinality": len(front),
        **ctrl,
    }
    path = f"results/{env_id}/metrics_seeds_{algo}_{exp_note}.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=not os.path.isfile(path))

    df = pd.DataFrame({
        "run_id": secrets.token_urlsafe(4)[:6], "training_seed": cfg.seed, "algo": algo,
        **{f"w{i}": W[:, i] for i in range(num_obj)}, **{f"r{i}": R[:, i] for i in range(num_obj)},
    })
    df["t"] = W[:, 0]
    if num_obj == 2:
        path = f"results/{env_id}/pref_line_{algo}_{exp_note}.csv"
    else:
        df["s"] = W[:, 1]
        path = f"results/{env_id}/pref_simplex_{algo}_{exp_note}.csv"
    df.to_csv(path, mode="a", index=False, header=not Path(path).is_file())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default=None, type=int)
    parser.add_argument("--r", default=None, type=int)
    parser.add_argument("--m", default='PreCo')
    parser.add_argument("--env", default="minecart", choices=CONFIG_REGISTRY.keys())
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--project_name",
        default="MORL-Baselines",
        type=str,
        help="Weights & Biases project name"
    )
    parser.add_argument(
        "--save_checkpoint",
        action="store_true",
        help="Save checkpoints"
    )
    args = parser.parse_args()

    cfg = CONFIG_REGISTRY[args.env]()
    cfg.MO_algo_name = args.m
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.r is not None:
        cfg.r_dim = args.r
    cfg.use_wandb = args.use_wandb
    cfg.project_name = args.project_name
    cfg.save_checkpoint = args.save_checkpoint
    env, agent = ENV_REGISTRY[args.env](cfg)

    best_agent, res_dic, Hs = TRAIN_REGISTRY[args.env](cfg, env, agent)
    res_dic, mean_rs, refs = test(cfg, env, best_agent)

    metrics = compute_metrics(
        mean_rs,
        refs,
        cfg.ref_point
    )

    print(
        "HV:", metrics["HV"],
        "EUM:", metrics["EUM"],
        "Sparsity:", metrics["Sparsity"],
        "Cardinality:", metrics["Cardinality"],
        "ND Ratio:", metrics["Non_Dominated_Ratio"],
        "Alignment:", metrics["Alignment"]
    )
    ctrl_metrics = compute_all_controllability_metrics(
        np.array(refs),
        np.array(mean_rs)
    )
    print(
        "Preference controllability:", ctrl_metrics["preference_controllability"],
        "Local sensitivity:", ctrl_metrics["local_sensitivity"],
        "Objective controllability:", [v for k, v in ctrl_metrics.items() if k.startswith("objective_controllability")]
    )
    print(cfg.seed, "seed")
    save_results(cfg, args.env, refs, mean_rs, algo="preco", exp_note="")
    
    plot_rewards(res_dic['rewards'], cfg, tag="train")
    np.set_printoptions(threshold=sys.maxsize)
    print(repr(np.array(mean_rs)), repr(np.array(refs)))

if __name__ == "__main__":
    main()