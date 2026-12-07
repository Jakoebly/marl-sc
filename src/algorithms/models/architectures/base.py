import math
from abc import ABC, abstractmethod
from gymnasium.spaces import Space
from typing import Dict, Any, List, Optional, Tuple
import torch
import torch.nn as nn


class NetworkArchitecture(ABC):
    """Implements a base class for network architecture building blocks.
    All architecture implementations (MLP / GRU) should inherit
    from this class and implement the build() method.
    """
    
    @abstractmethod
    def build(
        self,
        input_dim: int,
        output_dim: int,
        config: Dict[str, Any],
        action_space: Optional[Space] = None,
        name: str = "",
        obs_layout: Optional[Dict[str, Any]] = None,
    ) -> nn.Module:
        """Builds a network module.

        Args:
            input_dim (int): Input dimension for the network
            output_dim (int): Output dimension for the network
            config (Dict[str, Any]): Architecture-specific configuration dictionary
            action_space (Optional[Space]): Action space for the network.
            name (str): Optional name prefix for layers (for debugging)
            obs_layout (Optional[Dict[str, Any]]): Per-SKU observation layout, used
                by architectures that tokenize the observation (e.g. attention).
                Ignored by flat architectures (MLP, GRU).

        Returns:
            nn.Module: PyTorch module implementing the architecture
        """
        pass


class PerSkuNetwork(nn.Module):
    """Implements a base class for networks that read the flat observation SKU by
    SKU (attention, sku_shared). It parses the per-SKU layout of one warehouse
    block, checks that the flat input splits into whole blocks, and gathers each
    block's per-SKU and context columns. The gather indices are non-persistent
    buffers, so state dicts do not depend on the number of SKUs.
    """

    def __init__(self, input_dim: int, obs_layout: Dict[str, Any]):
        """Parses the observation layout of one warehouse block.

        Args:
            input_dim (int): Length of the flat input, a multiple of the block size
                (one block for a local actor, ``1 + n_warehouses`` for a MAPPO critic).
            obs_layout (Dict[str, Any]): Layout of one block, as returned by
                ``InventoryEnvironment._compute_obs_layout``.
        """

        super().__init__()
        name = type(self).__name__

        # Parse observation layout (one warehouse block)
        block_size = int(obs_layout["block_size"])
        n_skus = int(obs_layout["n_skus"])
        per_sku_indices: List[List[int]] = obs_layout["per_sku_indices"]
        context_indices: List[int] = obs_layout["context_indices"]

        # Validate block size and ensure the flat observation splits evenly into blocks
        if block_size <= 0:
            raise ValueError(f"{name}: invalid block_size {block_size}")
        if input_dim % block_size != 0:
            raise ValueError(
                f"{name}: input_dim ({input_dim}) is not a multiple of "
                f"block_size ({block_size}); cannot tokenize per-SKU."
            )
        n_blocks = input_dim // block_size

        # Validate that every SKU exposes the same number of per-SKU features
        per_sku_feat = len(per_sku_indices[0]) if n_skus > 0 else 0
        if any(len(idx) != per_sku_feat for idx in per_sku_indices):
            raise ValueError(
                f"{name}: inconsistent per-SKU feature counts across SKUs"
            )
        if per_sku_feat == 0:
            raise ValueError(
                f"{name}: no per-SKU features found in observation layout"
            )

        # Store layout dimensions used during the forward pass
        self.block_size = block_size
        self.n_blocks = n_blocks
        self.n_skus = n_skus
        self.per_sku_feat = per_sku_feat
        self.context_size = len(context_indices)

        # Build flattened gather index for per-SKU columns within one block
        sku_flat = [c for row in per_sku_indices for c in row]
        self.register_buffer(
            "sku_flat_idx", torch.tensor(sku_flat, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "context_idx",
            torch.tensor(context_indices, dtype=torch.long),
            persistent=False,
        )

    def _gather_blocks(self, x: torch.Tensor) -> Tuple[torch.Size, torch.Tensor, torch.Tensor]:
        """Collapses the leading dimensions of a flat input into one batch
        dimension and gathers every block's per-SKU and context columns.

        Args:
            x (torch.Tensor): Flat observation tensor with shape
                ``(..., n_blocks * block_size)`` (typically ``(B, input_dim)``).

        Returns:
            leading (torch.Size): Leading dimensions of ``x``, to restore on the output.
            sku (torch.Tensor): Per-SKU columns. Shape: ``(batch, n_blocks, n_skus, per_sku_feat)``.
            ctx (torch.Tensor): Context columns. Shape: ``(batch, n_blocks, context_size)``.
        """

        # Check the input length
        leading = x.shape[:-1]
        total = x.shape[-1]
        expected = self.n_blocks * self.block_size
        if total != expected:
            raise ValueError(
                f"{type(self).__name__}.forward: expected last dim {expected} "
                f"(n_blocks={self.n_blocks} * block_size={self.block_size}), got {total}"
            )

        # Collapse leading dimensions into a single batch dimension
        batch = math.prod(leading) if len(leading) > 0 else 1
        x = x.reshape(batch, self.n_blocks, self.block_size)

        # Gather per-SKU and context columns of every block
        sku = x[..., self.sku_flat_idx].reshape(
            batch, self.n_blocks, self.n_skus, self.per_sku_feat
        )
        ctx = x[..., self.context_idx]

        return leading, sku, ctx

