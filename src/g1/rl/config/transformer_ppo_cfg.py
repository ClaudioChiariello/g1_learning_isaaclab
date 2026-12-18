"""This is used by the actor_CFG in the agent_cfg.py to allow it to use the transformer has its own network"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg


@configclass
class RslRlTransformerModelCfg(RslRlMLPModelCfg):
    """Configuration for a Transformer-enhanced MLP model."""

    class_name: str = (
        "g1.rl.modules.transformer_mlp_model:TransformerMLPModel" # the resolve callable function of rsl-rl will help
    )

    # Transformer configuration
    d_model: int = 128
    nhead: int = 4
    num_transformer_layers: int = 2
    dropout: float = 0.0
    patch_size: int = 16
    """Numbers per token: each observation group is cut into chunks of this size, one token per chunk.
    1 gives one token per number, which needs far more GPU memory (attention cost grows with tokens squared)."""