from functools import partial
from typing import Callable

import torch
import torch.nn.functional as F

from gaussian_splatting import Camera, GaussianModel
from gaussian_splatting.dataset import CameraDataset
from gaussian_splatting.utils import RGB2SH, unproject_world

from .abc import AbstractDensifier, DensificationInstruct, DensifierWrapper
from .trainer import DensificationTrainer


def mean_filter(image: torch.Tensor, kernel: int) -> torch.Tensor:
    """Box filter. ``image`` is ``H x W`` and the output keeps that size."""
    if kernel <= 1:
        return image
    pad = kernel // 2
    x = image[None, None]
    # reflect keeps the border average from being pulled toward zero. Fall
    # back when the image is smaller than the padding reflect can accept.
    if image.shape[-2] > pad and image.shape[-1] > pad:
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        return F.avg_pool2d(x, kernel_size=kernel, stride=1)[0, 0]
    return F.avg_pool2d(x, kernel_size=kernel, stride=1, padding=pad)[0, 0]


def topk_mask(score: torch.Tensor, mask: torch.Tensor, budget: int) -> torch.Tensor:
    count = int(mask.sum().item())
    if count <= budget:
        return mask
    if budget <= 0:
        return torch.zeros_like(mask)
    indices = mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    keep = torch.topk(score.reshape(-1)[indices], budget).indices
    chosen = torch.zeros(mask.numel(), dtype=torch.bool, device=mask.device)
    chosen[indices[keep]] = True
    return chosen.view_as(mask)


class DepthDensifier(DensifierWrapper):
    """Add Gaussians on every step where the render disagrees with the ground truth.

    Candidates are pixels whose ground-truth depth mask is above
    ``depth_densify_depth_mask_threshold``. Inside that region, the mean-filtered
    absolute error is thresholded and the highest scores are kept. Each selected
    pixel is unprojected with that pixel's ground-truth depth.

    ``depth_densify_limit_per_step`` caps one step: extra pixels above the
    threshold are dropped by keeping the highest scores. ``depth_densify_limit_total``
    caps the model. Once that many points are present, later steps add nothing.
    """

    def __init__(
        self, base_densifier: AbstractDensifier,
        depth_densify_error_threshold=0.1,
        depth_densify_kernel=5,
        depth_densify_depth_mask_threshold=0.5,
        depth_densify_depth_is_inversed=True,
        depth_densify_min_scale=1e-6,
        depth_densify_init_opacity=0.8,
        depth_densify_from_iter=500,
        depth_densify_until_iter=15000,
        depth_densify_limit_per_step=1000,
        depth_densify_limit_total=10000*1000,
    ):
        super().__init__(base_densifier)
        if depth_densify_kernel < 1 or depth_densify_kernel % 2 == 0:
            raise ValueError(f"depth_densify_kernel must be a positive odd integer, got {depth_densify_kernel}")
        self.depth_densify_error_threshold = depth_densify_error_threshold
        self.depth_densify_kernel = depth_densify_kernel
        self.depth_densify_depth_mask_threshold = depth_densify_depth_mask_threshold
        self.depth_densify_depth_is_inversed = depth_densify_depth_is_inversed
        self.depth_densify_min_scale = depth_densify_min_scale
        self.depth_densify_init_opacity = depth_densify_init_opacity
        self.depth_densify_from_iter = depth_densify_from_iter
        self.depth_densify_until_iter = depth_densify_until_iter
        self.depth_densify_limit_per_step = depth_densify_limit_per_step
        self.depth_densify_limit_total = depth_densify_limit_total

    def new_points(self, camera: Camera, depth: torch.Tensor, gt: torch.Tensor, indices: torch.Tensor) -> DensificationInstruct:
        if not indices.any():
            return DensificationInstruct()
        device = self.model._xyz.device
        dtype = self.model._xyz.dtype

        xyz = unproject_world(depth, camera.K, camera.R, camera.T, indices).detach()

        colors = gt.permute(1, 2, 0)[indices].detach()
        n = xyz.shape[0]
        features_dc = RGB2SH(colors).unsqueeze(1).contiguous()
        n_rest = (self.model.max_sh_degree + 1) ** 2 - 1
        features_rest = torch.zeros((n, n_rest, 3), device=device, dtype=dtype)

        opacity = self.model.inverse_opacity_activation(
            torch.full((n, 1), self.depth_densify_init_opacity, device=device, dtype=dtype)
        )

        fx = camera.K[0, 0]
        fy = camera.K[1, 1]
        pixel = depth[indices] * self.depth_densify_kernel / torch.sqrt(fx * fy)
        scaling = self.model.scaling_inverse_activation(pixel.clamp_min(self.depth_densify_min_scale))
        scaling = scaling[:, None].repeat(1, 3)

        rotation = torch.zeros((n, 4), device=device, dtype=dtype)
        rotation[:, 0] = 1

        return DensificationInstruct(
            new_xyz=xyz.contiguous(),
            new_features_dc=features_dc,
            new_features_rest=features_rest,
            new_opacity=opacity.contiguous(),
            new_scaling=scaling.contiguous(),
            new_rotation=rotation,
        )

    def densify(self, out, camera: Camera, remaining: int) -> DensificationInstruct:
        budget = min(self.depth_densify_limit_per_step, remaining)
        if budget <= 0:
            return DensificationInstruct()
        if camera.ground_truth_image is None or camera.ground_truth_depth is None:
            return DensificationInstruct()
        render = out["render"].detach()
        gt = camera.ground_truth_image
        depth = camera.ground_truth_depth.detach()
        if self.depth_densify_depth_is_inversed:
            depth = self.model.inverse_depth(depth)
        error = mean_filter((render - gt).abs().mean(dim=0), self.depth_densify_kernel)
        selection_mask = (
            (camera.ground_truth_depth_mask > self.depth_densify_depth_mask_threshold) &
            (error > self.depth_densify_error_threshold) &
            (depth > 0)
        )
        selection_mask = topk_mask(error, selection_mask, budget)
        return self.new_points(camera, depth, gt, selection_mask)

    def densify_and_prune(self, loss, out, camera, step: int) -> DensificationInstruct:
        ret = super().densify_and_prune(loss, out, camera, step)
        if not self.depth_densify_from_iter <= step <= self.depth_densify_until_iter:
            return ret
        n = self.model.get_xyz.shape[0]
        if ret.remove_mask is not None:
            n -= int(ret.remove_mask.sum().item())
        if ret.new_xyz is not None:
            n += ret.new_xyz.shape[0]
        remaining = self.depth_densify_limit_total - n
        if remaining <= 0:
            return ret
        return self.densify(out, camera, remaining).merge(ret)


def DepthDensifierWrapper(
        base_densifier_constructor: Callable[..., AbstractDensifier],
        model: GaussianModel,
        dataset: CameraDataset,
        *args,
        depth_densify_error_threshold=0.1,
        depth_densify_kernel=5,
        depth_densify_depth_mask_threshold=0.5,
        depth_densify_depth_is_inversed=True,
        depth_densify_min_scale=1e-6,
        depth_densify_init_opacity=0.1,
        depth_densify_from_iter=500,
        depth_densify_until_iter=15000,
        depth_densify_limit_per_step=1000,
        depth_densify_limit_total=10000*1000,
        **configs):
    return DepthDensifier(
        base_densifier_constructor(model, dataset, *args, **configs),
        depth_densify_error_threshold=depth_densify_error_threshold,
        depth_densify_kernel=depth_densify_kernel,
        depth_densify_depth_mask_threshold=depth_densify_depth_mask_threshold,
        depth_densify_depth_is_inversed=depth_densify_depth_is_inversed,
        depth_densify_min_scale=depth_densify_min_scale,
        depth_densify_init_opacity=depth_densify_init_opacity,
        depth_densify_from_iter=depth_densify_from_iter,
        depth_densify_until_iter=depth_densify_until_iter,
        depth_densify_limit_per_step=depth_densify_limit_per_step,
        depth_densify_limit_total=depth_densify_limit_total,
    )


def DepthDensifierTrainerWrapper(
        base_densifier_constructor: Callable[..., AbstractDensifier],
        model: GaussianModel, dataset: CameraDataset, *args,
        **configs):
    return DensificationTrainer.from_densifier_constructor(
        partial(DepthDensifierWrapper, base_densifier_constructor),
        model, dataset, *args,
        **configs
    )
