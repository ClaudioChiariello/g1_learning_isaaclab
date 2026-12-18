
import gymnasium as gym

_PACKAGE = "g1"


gym.register(
    id="IsaacTutorial-Attention-Contact-G1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PACKAGE}.env.env_cfg:G1AttentionEnvCfg", # equivalent to "from isaaclab.envs import ManagerBasedRLEnv"
        "rsl_rl_cfg_entry_point": f"{_PACKAGE}.agents.rsl_rl_ppo_cfg:G1AttentionPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

"""The kwargs are equivalent to:
env_cfg_g1 = G1AttentionEnvCfg() -> ManagerBasedRlEnvCFG
agent_cfg_g1 = G1AttentionPPORunnerCfg()

Quando farà 
    env = gym.make()
            |
sarà equivalente a 
    env = ManagerBasedRLEnv(env_cfg_g1)

Mentre l'agent_cfg lo passa, insieme all'env_cfg all'OnPoliCYRUNNER



in isaaclab/scripts/train.py you will see this flow

gym.make() instantiates the environment
    env = gym.make(args_cli.task, cfg=env_cfg)

Gymnasium retrieves the registered entry point:
    entry_point="isaaclab.envs:ManagerBasedRLEnv"
and effectively executes:
    env = ManagerBasedRLEnv(cfg=env_cfg)

The env_cfg defines the robot, scene, observations, actions, rewards, terminations, etc.

The environment is wrapped for RSL-RL
    env = RslRlVecEnvWrapper(env)

This adapts the Isaac Lab environment interface to the interface expected by RSL-RL.
3. OnPolicyRunner receives the environment and agent configuration
    runner = OnPolicyRunner(    env,    agent_cfg.to_dict(),    log_dir=log_dir,    device=agent_cfg.device,) 

Finally:
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=True
    )
"""



gym.register(
    id="IsaacTutorial-Attention-Contact-G1-Camera",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PACKAGE}.camera_env_cfg:SO101VialCameraEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_PACKAGE}.agents.rsl_rl_distillation_cfg:SO101CameraDistillationRunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": f"{_PACKAGE}.agents.rsl_rl_ppo_cfg:SO101CameraPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
