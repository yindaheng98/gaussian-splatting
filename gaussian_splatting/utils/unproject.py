import torch


def unproject(depth, K, indices=None):
    """Camera-space points from ``depth``. ``indices`` selects pixels.

    ``None`` returns the full ``H x W x 3`` map. A boolean ``H x W`` mask or
    coordinate arrays ``(rows, cols)`` return only those pixels, shaped ``N x 3``.
    """
    height, width = depth.shape
    K = K.to(device=depth.device, dtype=depth.dtype)
    uv = torch.ones((height, width, 3), dtype=depth.dtype, device=depth.device)
    uv[..., 0] = torch.arange(0, width, dtype=depth.dtype).unsqueeze(0).expand(height, -1)
    uv[..., 1] = torch.arange(0, height, dtype=depth.dtype).unsqueeze(1).expand(-1, width)
    if indices is None:
        uv = uv.reshape(-1, 3)
        depth = depth.reshape(-1)
    else:
        uv = uv[indices]
        depth = depth[indices]
    xyz = (torch.inverse(K) @ uv.T * depth).T
    if indices is None:
        xyz = xyz.reshape(height, width, 3)
    return xyz


def unproject_world(depth, K, R, T, indices=None):
    """World-space points. ``cam = R @ world + T``."""
    return (unproject(depth, K, indices) - T) @ R
