"""RSL-RL PPO configurations for the state teacher and the from-scratch wrist-camera policy."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


from g1.rl.config.transformer_ppo_cfg import RslRlTransformerModelCfg
from isaaclab_tasks.utils import PresetCfg


 
 

STATE_POLICY_CFG = RslRlTransformerModelCfg(
    hidden_dims=[256, 128],
    activation="elu",
    obs_normalization=True,
    d_model=128,
    nhead=4,
    num_transformer_layers=2,
    dropout=0.0,
    patch_size=16,
    distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
 
)


STATE_CRITIC_CFG = RslRlMLPModelCfg(
    obs_normalization=True,
    hidden_dims=[512, 256, 128],
    activation="elu",
)


ALGO_CFG = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.005,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.995,
    lam=0.90,
    desired_kl=0.01,
    max_grad_norm=1.0,
)


@configclass
class G1AttentionPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    num_steps_per_env = 32
    max_iterations = 15000
    save_interval = 250
    experiment_name = "g1_attention_contact"
    obs_groups = {"actor": ["policy", "proprio"], "critic": ["policy", "proprio", "privileged_proprio"]}
    actor = STATE_POLICY_CFG
    critic = STATE_CRITIC_CFG
    algorithm = ALGO_CFG

 
# @configclass
# class SO101CameraPPORunnerCfg(SO101StatePPORunnerCfg):
#     """Wrist-camera policy trained from scratch: wrist RGB and proprioception actor, privileged state critic."""

#     max_iterations = 2500
#     save_interval = 100
#     experiment_name = "so101_vial_camera"
#     obs_groups = {"actor": ["wrist_rgb", "proprioception"], "critic": ["critic"]}
#     actor = RslRlCNNModelCfg(
#         # Same encoder as the distillation student.
#         cnn_cfg=RslRlCNNModelCfg.CNNCfg(
#             output_channels=[16, 32, 32], kernel_size=[5, 3, 3], stride=[2, 2, 2], activation="elu"
#         ),
#         hidden_dims=[256, 128],
#         activation="elu",
#         obs_normalization=True,
#         distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.2, std_type="log", std_range=(0.05, 0.3)),
#     )
