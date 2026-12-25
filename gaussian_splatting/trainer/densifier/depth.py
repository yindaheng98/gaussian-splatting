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
    """Collect depth candidates per view, then add them together.

    Each step replaces the stored points of the current view. Every
    ``depth_densify_interval`` steps the stored points from all views are
    ranked together, the top scores are added, and the store is cleared.
    """

    def __init__(
        self, base_densifier: AbstractDensifier,
        depth_densify_error_threshold=0.1,
        depth_densify_kernel=5,
        depth_densify_depth_mask_threshold=0.5,
        depth_densify_image_mask_threshold=0,
        depth_densify_depth_is_inversed=True,
        depth_densify_min_scale=1e-6,
        depth_densify_init_opacity=0.8,
        depth_densify_from_iter=500,
        depth_densify_until_iter=15000,
        depth_densify_interval=100,
        depth_densify_limit_per_step=10000,
        depth_densify_limit_total=10000*1000,
    ):
        super().__init__(base_densifier)
        if depth_densify_kernel < 1 or depth_densify_kernel % 2 == 0:
            raise ValueError(f"depth_densify_kernel must be a positive odd integer, got {depth_densify_kernel}")
        self.depth_densify_error_threshold = depth_densify_error_threshold
        self.depth_densify_kernel = depth_densify_kernel
        self.depth_densify_depth_mask_threshold = depth_densify_depth_mask_threshold
        self.depth_densify_image_mask_threshold = depth_densify_image_mask_threshold
        self.depth_densify_depth_is_inversed = depth_densify_depth_is_inversed
        self.depth_densify_min_scale = depth_densify_min_scale
        self.depth_densify_init_opacity = depth_densify_init_opacity
        self.depth_densify_from_iter = depth_densify_from_iter
        self.depth_densify_until_iter = depth_densify_until_iter
        self.depth_densify_interval = depth_densify_interval
        self.depth_densify_limit_per_step = depth_densify_limit_per_step
        self.depth_densify_limit_total = depth_densify_limit_total
        self.candidates = {}

    def new_points(self, camera: Camera, depth: torch.Tensor, gt: torch.Tensor, indices: torch.Tensor):
        xyz = unproject_world(depth, camera.K, camera.R, camera.T, indices).detach()
        colors = gt.permute(1, 2, 0)[indices].detach()

        fx = camera.K[0, 0]
        fy = camera.K[1, 1]
        pixel = depth[indices] * self.depth_densify_kernel / torch.sqrt(fx * fy)
        scaling = self.model.scaling_inverse_activation(pixel.clamp_min(self.depth_densify_min_scale))
        return {
            "xyz": xyz.contiguous(),
            "colors": colors.contiguous(),
            "scaling": scaling.contiguous(),
        }

    def update_densification_stats(self, out, camera: Camera):
        key = camera.ground_truth_image_path
        if camera.ground_truth_image is None or camera.ground_truth_depth is None:
            self.candidates.pop(key, None)
            return
        render = out["render"].detach()
        gt = camera.ground_truth_image
        depth = camera.ground_truth_depth.detach()
        if self.depth_densify_depth_is_inversed:
            depth = self.model.inverse_depth(depth)
        error = mean_filter((render - gt).abs().mean(dim=0), self.depth_densify_kernel)
        selection_mask = (
            (error > self.depth_densify_error_threshold) &
            (depth > 0)
        )
        if camera.ground_truth_depth_mask is not None:
            selection_mask = selection_mask & (
                camera.ground_truth_depth_mask > self.depth_densify_depth_mask_threshold
            )
        if camera.ground_truth_image_mask is not None:
            selection_mask = selection_mask & (
                camera.ground_truth_image_mask > self.depth_densify_image_mask_threshold
            )
        if not selection_mask.any():
            self.candidates.pop(key, None)
            return
        self.candidates[key] = {
            "score": error[selection_mask],
            **self.new_points(camera, depth, gt, selection_mask),
        }

    def densify(self, remaining: int) -> DensificationInstruct:
        budget = min(self.depth_densify_limit_per_step, remaining)
        if budget <= 0 or len(self.candidates) == 0:
            return DensificationInstruct()
        stored = list(self.candidates.values())
        score = torch.cat([item["score"] for item in stored])
        chosen = topk_mask(score, torch.ones(score.shape[0], dtype=torch.bool, device=score.device), budget)
        n = int(chosen.sum().item())
        if n == 0:
            return DensificationInstruct()

        xyz = torch.cat([item["xyz"] for item in stored])[chosen]
        colors = torch.cat([item["colors"] for item in stored])[chosen]
        scaling = torch.cat([item["scaling"] for item in stored])[chosen]
        device, dtype = xyz.device, xyz.dtype
        rotation = torch.zeros((n, 4), device=device, dtype=dtype)
        rotation[:, 0] = 1
        n_rest = (self.model.max_sh_degree + 1) ** 2 - 1
        return DensificationInstruct(
            new_xyz=xyz,
            new_features_dc=RGB2SH(colors).unsqueeze(1),
            new_features_rest=torch.zeros((n, n_rest, 3), device=device, dtype=dtype),
            new_opacity=self.model.inverse_opacity_activation(
                torch.full((n, 1), self.depth_densify_init_opacity, device=device, dtype=dtype)
            ),
            new_scaling=scaling[:, None].repeat(1, 3),
            new_rotation=rotation,
        )

    def densify_and_prune(self, loss, out, camera, step: int) -> DensificationInstruct:
        ret = super().densify_and_prune(loss, out, camera, step)
        if not self.depth_densify_from_iter <= step <= self.depth_densify_until_iter:
            return ret
        self.update_densification_stats(out, camera)
        if step % self.depth_densify_interval != 0:
            return ret
        n = self.model.get_xyz.shape[0]
        if ret.remove_mask is not None:
            n -= int(ret.remove_mask.sum().item())
        if ret.new_xyz is not None:
            n += ret.new_xyz.shape[0]
        remaining = self.depth_densify_limit_total - n
        if remaining <= 0:
            return ret
        added = self.densify(remaining)
        self.candidates.clear()
        return added.merge(ret)


def DepthDensifierWrapper(
        base_densifier_constructor: Callable[..., AbstractDensifier],
        model: GaussianModel,
        dataset: CameraDataset,
        *args,
        depth_densify_error_threshold=0.1,
        depth_densify_kernel=5,
        depth_densify_depth_mask_threshold=0.5,
        depth_densify_image_mask_threshold=0,
        depth_densify_depth_is_inversed=True,
        depth_densify_min_scale=1e-6,
        depth_densify_init_opacity=0.1,
        depth_densify_from_iter=500,
        depth_densify_until_iter=15000,
        depth_densify_interval=100,
        depth_densify_limit_per_step=10000,
        depth_densify_limit_total=10000*1000,
        **configs):
    return DepthDensifier(
        base_densifier_constructor(model, dataset, *args, **configs),
        depth_densify_error_threshold=depth_densify_error_threshold,
        depth_densify_kernel=depth_densify_kernel,
        depth_densify_depth_mask_threshold=depth_densify_depth_mask_threshold,
        depth_densify_image_mask_threshold=depth_densify_image_mask_threshold,
        depth_densify_depth_is_inversed=depth_densify_depth_is_inversed,
        depth_densify_min_scale=depth_densify_min_scale,
        depth_densify_init_opacity=depth_densify_init_opacity,
        depth_densify_from_iter=depth_densify_from_iter,
        depth_densify_until_iter=depth_densify_until_iter,
        depth_densify_interval=depth_densify_interval,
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
