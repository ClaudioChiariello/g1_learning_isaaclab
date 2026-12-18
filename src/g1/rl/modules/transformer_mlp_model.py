"""MLPModel extended with a Transformer encoder (rsl_rl 5.x and 6.x).

Architecture:
    Observations
        -> Normalization
        -> Tokenization          (each group cut into chunks of patch_size numbers, one token per chunk)
        -> Feature embedding     (each chunk becomes one d_model token)
        -> Positional embedding  (learned, one per token)
        -> Transformer encoder
        -> Mean pooling
        -> MLP
        -> Output distribution (optional)
"""

"""so, the token is a representation of some observations (16 in my case, 
because I defined num_obs_per_group/num_path = 16), it goes through the future_embedding linear layer, 
to get another representation in a larger space (from 16 obs to 128 latent obs), then add a position embedding
and finally goes in the transformer, in which each token attend each other and get more informations about the 
structure of the observations"""

import copy

import torch
import torch.nn as nn

from rsl_rl.models import MLPModel
from rsl_rl.models.mlp_model import _OnnxMLPModel, _TorchMLPModel



"""obs_groups = {
    "actor": ["policy", "proprioception"],
    "critic": ["policy". "proprioception", "privileged"],
}
"""
class TokenTransformerEncoder(nn.Module):
    """Cut the observation vector into tokens, run self-attention and pool the tokens.

    Each observation group is cut into chunks of ``patch_size`` numbers, and every chunk becomes one
    token (the last chunk of a group is zero-padded). A chunk never mixes two groups.
    ``patch_size=1`` gives one token per number.
    """

    def __init__(
        self, group_dims: list[int], patch_size: int, d_model: int, nhead: int, num_layers: int, dropout: float
    ) -> None:
        super().__init__()
        # Index that gathers the flat observation into [num_tokens * patch_size] slots.
        # Padding slots point at an extra zero appended at the end (index = obs_dim).
        obs_dim = sum(group_dims)
        index, start = [], 0
        for dim in group_dims:
            num_patches = -(-dim // patch_size)  # ceil
            """ceil(70/16) -> num_pathes = 5"""
            for i in range(num_patches * patch_size):
                """num_patches * patch-size = 5*16= 80, so this for iterates 80 times"""
                index.append(start + i if i < dim else obs_dim)
                """index is a vector [0, 1, 2, ..., 69, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160]"""
            start += dim

        """Now create the attribute self.token_index with the following command, that convert the list of indices into a tensor
            """

        """
        After created the tokens, I have these representations
            obsgroup1 → represented by : Token 1, 2, 3, 4, 5
            obsgroup2 → represented by : Token 6, 7, 8, 9, 10, 11"""
        self.register_buffer("token_index", torch.tensor(index, dtype=torch.long), persistent=False)
        self.patch_size = patch_size

        """YOu are constructing a vector 
        self.token_index = [
            0, 1, ..., 69,
            # 10 padding indices
            160, 160, 160, 160, 160,
            160, 160, 160, 160, 160,

            70, 71, ..., 159,
            # 6 padding indices
            160, 160, 160, 160, 160, 160
        ]
        """


        """len(index) = 176"""
        self.num_tokens = len(index) // patch_size # 176/16 = 11
        # I hav e 11 token, each of one contains 16 observation values
        """Tokenization preserves the group boundaries, I created tokens that doesn not contains mixxed informations between groups
        , but attention is not restricted by those boundaries."""


        # Embed each chunk of patch_size numbers into a d_model-dimensional token.
        self.feature_embedding = nn.Linear(patch_size, d_model)
        # Learnable embedding identifying each token's position.
        self.position_embedding = nn.Parameter(torch.zeros(1, self.num_tokens, d_model)) # size (1, 11, 128)
        # Now I will initialize the positional embeddings with small random values, that are learnable.
        nn.init.normal_(self.position_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, # token embedded dimension as input. The output will have the same dimension
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [num_envs, obs_dim] -> [num_envs, obs_dim + 1] (one zero for padding)
        x = torch.cat([x, torch.zeros_like(x[:, :1])], dim=-1)
        """he appended zero at index 160."""   


        x = x[:, self.token_index]

        """After this sampling, the new shape is x.shape = (4096, 176)
        basically, you have added the padding to the tensor with this instruction, but without the token_index you 
        would have mixed information from different observation groups."""

        # old shape is  [num_envs, token_indices] (num_env, 176)
        x = x.reshape(x.shape[0], self.num_tokens, self.patch_size)
        # the new shape now is  [num_envs, num_tokens, patch_size] (4096, 11, 16)

        x = self.feature_embedding(x)
        # pass through the first linear layer. Output shape is x.shape = (4096, 11, 128)

        x = x + self.position_embedding

        x = self.transformer(x)

        # The shape remains (4096, 11, 128), but now each token representation is now informed by the other tokens through self-attention.

        # Pool the tokens into one representation: [num_envs, d_model]
        return x.mean(dim=1)
        "it is not automatically a temporal Transformer. Even though it uses self-attention, "
        "it has no memory of previous simulation steps unless your observations explicitly contain a history"
        """Your implementation prevents patches from crossing observation group boundaries,
        but not individual observation term boundaries, for instance, a token representations could contain
        [joint positions, joint velocities, part of another observation term] that are part of proproceptive observations
        """




class TransformerMLPModel(MLPModel):
    """MLPModel whose MLP head receives the pooled Transformer output instead of the raw observations."""

    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        hidden_dims=(256, 256, 256),
        activation="elu",
        obs_normalization=False,
        distribution_cfg=None,
        d_model=128,
        nhead=4,
        num_transformer_layers=2,
        dropout=0.0,
        patch_size=16,
    ):
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")

        # MLPModel.__init__ calls _get_latent_dim() to size the MLP, so set d_model first.
        self.d_model = d_model

        # Observation groups, normalization, MLP head and output distribution.
        # (rsl_rl 5.x has no ``network_cfg`` argument, so it is not passed.)
        super().__init__(
            obs=obs,
            obs_groups=obs_groups,
            obs_set=obs_set,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )

        """return the dim of each group of the obs_group: 
            - obsgroup1 -> dim 70
            - obsgroup1 -> dim 90
            group_dims = [70, 90]        """
        group_dims = [obs[group].shape[-1] for group in self.obs_groups]
        self.encoder = TokenTransformerEncoder(
            group_dims, patch_size, d_model, nhead, num_transformer_layers, dropout
        )

    def _get_latent_dim(self):
        """The MLP instantiante the mlp as:
                MLP(self._get_latent_dim(), mlp_output_dim, hidden_dims, activation)
        but instead of using its get_latend_dim -> that return obs dim
                    it will receive the d_model -> the output of transformers encoder 
                    
                    Original MLP:
                    160 → 256 → 256 → 256 → 29

                    Your MLP:
                    128 → 256 → 256 → 256 → 29"""
        return self.d_model

    def get_latent(self, obs, masks=None, hidden_state=None):
        # Concatenate the selected observation groups and normalize: [num_envs, obs_dim]
        x = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
        x = self.obs_normalizer(x)
        # Transformer encoder: [num_envs, d_model]
        return self.encoder(x) 
    """With this, you see that the transformer is on top of the MLP. Because the father class
    when called the get_latent, used just the obs_normalizer and then passed in the self.mlp
    
    Now, when In the forward method of MLPModel they will call the get_latent, the latent will first pass on the 
    self.encoder, and then in the self.mlp"""

    # rsl_rl's export copies only the normalizer and the MLP; these wrappers add the encoder,
    # so the exported policy (play, deployment) runs the full network.
    def as_jit(self):
        return _TorchTransformerMLPModel(self)

    def as_onnx(self, *args, **kwargs):
        return _OnnxTransformerMLPModel(self, *args, **kwargs)


class _TorchTransformerMLPModel(_TorchMLPModel):
    """TorchScript export: normalizer -> encoder -> MLP -> deterministic output."""

    def __init__(self, model: TransformerMLPModel) -> None:
        super().__init__(model)
        self.encoder = copy.deepcopy(model.encoder)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        x = self.encoder(x)
        return self.deterministic_output(self.mlp(x))


class _OnnxTransformerMLPModel(_OnnxMLPModel):
    """ONNX export: normalizer -> encoder -> MLP -> deterministic output."""

    def __init__(self, model: TransformerMLPModel, *args, **kwargs) -> None:
        super().__init__(model, *args, **kwargs)
        self.encoder = copy.deepcopy(model.encoder)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        x = self.encoder(x)
        return self.deterministic_output(self.mlp(x))


if __name__ == "__main__":
    # Quick shape check: python -m g1.rl.modules.transformer_mlp_model
    from tensordict import TensorDict

    obs = TensorDict({"policy": torch.randn(8, 48), "privileged": torch.randn(8, 20)}, batch_size=[8])
    obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}
    actor = TransformerMLPModel(obs, obs_groups, "actor", output_dim=12, hidden_dims=[256, 128])
    critic = TransformerMLPModel(obs, obs_groups, "critic", output_dim=1, hidden_dims=[256, 128])
    print("Actor shape:", actor(obs).shape)
    print("Critic shape:", critic(obs).shape)
