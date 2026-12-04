"""FasterGSVDA/Appearance/SB.py"""

import math
from typing import Callable

import torch

import Framework
from Methods.FasterGSVDA.Appearance.Base import AppearanceModel


class SB(AppearanceModel):
    """View-dependent appearance via spherical beta lobes as in Deformable Beta Splatting."""

    def __init__(self, appearance_config: Framework.ConfigParameterList) -> None:
        super().__init__(appearance_config)
        self.max_degree = self.appearance_config.SB.N_LOBES
        # the reference trains all lobes from the first iteration, so the degree schedule starts saturated
        self.active_degree = self.max_degree

    def _initialize_residual_parameters(self, n_primitives: int) -> None:
        """Creates and registers the initial spherical beta lobe parameters."""
        # raw sharpness starts at 0 (4 * exp -> 4) and raw lobe colors at 0; lobe axis angles are uniform like the reference
        residual_params = torch.zeros((n_primitives, self.appearance_config.SB.N_LOBES, 6), dtype=torch.float32, device='cuda')
        residual_params[..., 0].uniform_(0.0, math.pi)
        residual_params[..., 1].uniform_(0.0, 2.0 * math.pi)
        self._residual_params = torch.nn.Parameter(residual_params)

    def lr_schedulers(self, optimizer_config: Framework.ConfigParameterList) -> dict[str, Callable[[int], float]]:
        """Returns cosine-decay schedulers for the base color and lobe parameter learning rates."""
        if not optimizer_config.APPEARANCE_COSINE_DECAY.USE:
            return {}
        return {
            'base_colors': self._cosine_decay_policy(optimizer_config, optimizer_config.LEARNING_RATE_BASE_COLORS),
            'residual_params': self._cosine_decay_policy(optimizer_config, optimizer_config.LEARNING_RATE_RESIDUAL_PARAMS),
        }

    def increase_degree(self) -> None:
        """For spherical beta, all lobes are activated at once."""
        self.active_degree = self.max_degree

    def residual_colors(self, directions: torch.Tensor) -> torch.Tensor:
        """Evaluates the active spherical beta lobes for all Gaussians (N, 3)."""
        theta, phi, b = self._residual_params[:, :self.active_degree, 0:3].unbind(dim=-1)
        sin_theta = theta.sin()
        axes = torch.stack([sin_theta * phi.cos(), sin_theta * phi.sin(), theta.cos()], dim=-1)
        v_mu = (directions[:, None] * axes).sum(dim=-1)
        # the lobe only covers the hemisphere facing its axis; the safe base keeps the masked pow gradient finite
        facing = v_mu > 0.0
        weights = torch.where(facing, torch.where(facing, v_mu, 1.0) ** (4.0 * b.exp()), 0.0)
        lobe_colors = self.residual_activation(self._residual_params[:, :self.active_degree, 3:6])
        return (weights[..., None] * lobe_colors).sum(dim=1)
