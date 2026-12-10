from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from gymnasium.spaces import Space

from .base import NetworkArchitecture, PerSkuNetwork
from .mlp import MLPArchitecture


class SkuSharedNetwork(PerSkuNetwork):
    """Implements a per-SKU shared network: one small MLP is applied to every
    SKU's token and reads one number per token. Nothing in the network depends
    on the number of SKUs, so a policy trained on one catalogue size runs on
    another.

    The token of SKU k holds its per-SKU columns from every block, followed by
    the context columns (aggregates, warehouse ID) of every block, i.e.
    ``n_blocks * (per_sku_feat + context_size)`` values. A local actor sees one
    block; the MAPPO critic sees the agent's own block plus all warehouses'
    blocks, i.e. ``1 + n_warehouses``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        config: Dict[str, Any],
        obs_layout: Dict[str, Any],
    ):
        """Builds the shared token MLP.

        Args:
            input_dim (int): Length of the flat input (a multiple of the block size).
            output_dim (int): ``n_skus`` to return one number per SKU (actor means,
                or one value per SKU under reward decomposition), or 1 to return
                their sum (one value).
            config (Dict[str, Any]): Configuration dictionary with keys:
                - hidden_sizes (List[int]): Hidden layer sizes of the token MLP
                - activation (str): Activation function name
                - output_activation (Optional[str]): Activation of each token's number
                - last_layer_init_scale (float): Factor on the initial weights and bias of
                  the token MLP's last layer (default 1.0, PyTorch's initialisation)
            obs_layout (Dict[str, Any]): Per-SKU layout of one warehouse block.
        """

        # Parse the observation layout of one warehouse block
        super().__init__(input_dim, obs_layout)

        # The network reads one number per SKU, so only K numbers or their sum are possible
        if output_dim not in (self.n_skus, 1):
            raise ValueError(
                f"SkuSharedNetwork: output_dim must be n_skus ({self.n_skus}), one number per "
                f"SKU, or 1, their sum; got {output_dim}."
            )
        self.output_dim = output_dim

        # Build the MLP shared by all SKU tokens, which maps each token to one number
        self.token_dim = self.n_blocks * (self.per_sku_feat + self.context_size)
        self.token_mlp = MLPArchitecture().build(self.token_dim, 1, config)

        # Optionally shrink the initial last layer. The token inputs are not standardised (the
        # static descriptors reach 30), so with PyTorch's initialisation the untrained network
        # gives numbers whose size and sign depend on the seed; a small last layer starts every
        # SKU at about 0 instead (for the actor: order each SKU's last demand).
        last_layer_init_scale = float(config.get("last_layer_init_scale", 1.0))
        if last_layer_init_scale != 1.0:
            last_layer = [module for module in self.token_mlp.modules() if isinstance(module, nn.Linear)][-1]
            with torch.no_grad():
                last_layer.weight.mul_(last_layer_init_scale)
                last_layer.bias.mul_(last_layer_init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs the forward pass through the per-SKU shared network.

        Args:
            x (torch.Tensor): Flat observation tensor with shape
                ``(..., n_blocks * block_size)`` (typically ``(B, input_dim)``).

        Returns:
            torch.Tensor: Output tensor with shape ``(..., output_dim)``.
        """

        # Gather per-SKU and context columns of every block
        leading, sku, ctx = self._gather_blocks(x)
        batch = sku.shape[0]

        # Build each SKU's token: its columns from every block, then the context of every block
        sku = sku.permute(0, 2, 1, 3).reshape(batch, self.n_skus, self.n_blocks * self.per_sku_feat)
        ctx = ctx.reshape(batch, 1, self.n_blocks * self.context_size).expand(-1, self.n_skus, -1)
        tokens = torch.cat([sku, ctx], dim=-1)  # Shape: (batch, n_skus, token_dim)

        # Map every token to one number with the shared MLP
        out = self.token_mlp(tokens).squeeze(-1)  # Shape: (batch, n_skus)

        # Sum the SKUs' numbers when one value is asked for
        if self.output_dim == 1:
            out = out.sum(dim=-1, keepdim=True)  # Shape: (batch, 1)

        # Restore leading dimensions
        return out.reshape(*leading, self.output_dim)


class SkuSharedArchitecture(NetworkArchitecture):
    """Implements a per-SKU shared architecture by creating one MLP that is
    applied to every SKU's token (see :class:`SkuSharedNetwork`).
    """

    def build(
        self,
        input_dim: int,
        output_dim: int,
        config: Dict[str, Any],
        action_space: Optional[Space] = None,
        name: str = "",
        obs_layout: Optional[Dict[str, Any]] = None,
    ) -> nn.Module:
        """Builds a per-SKU shared network.

        Args:
            input_dim (int): Input dimension
            output_dim (int): Output dimension (``n_skus`` or 1)
            config (Dict[str, Any]): Configuration dictionary with keys:
                - hidden_sizes (List[int]): Hidden layer sizes of the token MLP
                - activation (str): Activation function name
                - output_activation (Optional[str]): Output activation (default: None)
                - last_layer_init_scale (float): Factor on the initial last layer (default: 1.0)
            action_space (Optional[Space]): Action space (unused).
            name (str): Optional name prefix
            obs_layout (Optional[Dict[str, Any]]): Per-SKU observation layout
                (required; injected by the RLModule from model_config).

        Returns:
            nn.Module: PyTorch module implementing the per-SKU shared architecture
        """
        if obs_layout is None:
            raise ValueError(
                "SkuSharedArchitecture requires obs_layout (per-SKU observation layout). "
                "It is injected by the RLModule from model_config['obs_layout']; ensure the "
                "algorithm wrapper sets it."
            )
        return SkuSharedNetwork(input_dim, output_dim, config, obs_layout)
