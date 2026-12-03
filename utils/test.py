import numpy as np
from morl_baselines.common.weights import equally_spaced_weights

def test(cfg, env, agent):
    print("testing！")
    rewards = []
    steps = []
    mean_rs = []

    ref_vec_list = equally_spaced_weights(
        dim=cfg.r_dim,
        n=cfg.num_eval_weights,
        seed=1000
    )

    for ref_vec in ref_vec_list:
        ref_in = ref_vec / np.linalg.norm(ref_vec)       # new
        ep_reward = np.zeros(cfg.r_dim)
        ep_step = 0

        for _ in range(cfg.test_eps):
            state = env.reset()[0]
            discount = 1.0                               # new

            for _ in range(cfg.max_steps):
                ep_step += 1
                state = np.concatenate([state, ref_in])  # was ref_vec
                action = agent.greedy_action(state)      # was agent.predict_action(state)
                next_state, reward, done, _, _ = env.step(action)
                state = next_state
                ep_reward += discount * reward           # was ep_reward += reward
                discount *= cfg.gamma                    # new

                if done:
                    break

        steps.append(ep_step / cfg.test_eps)
        mean_rs.append(ep_reward / cfg.test_eps)

    print("test done")
    env.close()
    return {'rewards': mean_rs}, mean_rs, ref_vec_list