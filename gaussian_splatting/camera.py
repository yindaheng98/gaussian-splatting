import os
from typing import NamedTuple, Callable, Tuple
import torch
import torch.nn.functional as F
import logging
from .utils import focal2fov, fov2focal, getK, getProjectionMatrix, getWorld2View2, read_image, read_image_mask, read_depth, read_depth_mask, matrix_to_quaternion


def identity_postprocess(camera: 'Camera', x: torch.Tensor) -> torch.Tensor:
    return x


class Camera(NamedTuple):
    image_height: int
    image_width: int
    FoVx: float
    FoVy: float
    K: torch.Tensor
    R: torch.Tensor
    T: torch.Tensor
    world_view_transform: torch.Tensor
    projection_matrix: torch.Tensor
    full_proj_transform: torch.Tensor
    camera_center: torch.Tensor
    quaternion: torch.Tensor
    ground_truth_image_path: str
    ground_truth_image_mask_path: str
    ground_truth_depth_path: str
    ground_truth_depth_mask_path: str
    ground_truth_image: torch.Tensor = None
    ground_truth_image_mask: torch.Tensor = None
    ground_truth_depth: torch.Tensor = None
    ground_truth_depth_mask: torch.Tensor = None
    postprocess: Callable[['Camera', torch.Tensor], torch.Tensor] = identity_postprocess
    bg_color: torch.Tensor = torch.tensor([0., 0., 0.])
    custom_data: dict = {}


def camera2dict(camera: Camera, id):
    Rt = torch.zeros((4, 4), device=camera.R.device)
    Rt[:3, :3] = camera.R
    Rt[:3, 3] = camera.T.to(camera.R.device)
    Rt[3, 3] = 1.0

    C2W = torch.linalg.inv(Rt)
    pos = C2W[:3, 3]
    rot = C2W[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id': id,
        'width': camera.image_width,
        'height': camera.image_height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fx': float(camera.K[0, 0].detach().cpu()),
        'fy': float(camera.K[1, 1].detach().cpu()),
        'ground_truth_image_path': camera.ground_truth_image_path.replace("\\", "/") if camera.ground_truth_image_path else None,
        'ground_truth_image_mask_path': camera.ground_truth_image_mask_path.replace("\\", "/") if camera.ground_truth_image_mask_path else None,
        'ground_truth_depth_path': camera.ground_truth_depth_path.replace("\\", "/") if camera.ground_truth_depth_path else None,
        'ground_truth_depth_mask_path': camera.ground_truth_depth_mask_path.replace("\\", "/") if camera.ground_truth_depth_mask_path else None,
        "img_name": os.path.basename(camera.ground_truth_image_path),  # necessary for SIBR_gaussianViewer_app
    }
    cx = float(camera.K[0, 2].detach().cpu())
    cy = float(camera.K[1, 2].detach().cpu())
    if cx != camera.image_width / 2.0:
        camera_entry['cx'] = cx
    if cy != camera.image_height / 2.0:
        camera_entry['cy'] = cy
    return camera_entry


def default_resize_if_mismatch(image: torch.Tensor, expected_height: int, expected_width: int):
    # Inria PILtoTorch resizes with Pillow's default BICUBIC before /255.
    # antialias=True is that cubic in both directions. Each axis uses
    # scale = max(1, src / dst): shrinking widens the kernel into a low-pass,
    # enlarging keeps the 4-tap cubic. align_corners=False is Pillow's
    # pixel-center map, (u + 0.5) * new / old - 0.5.
    return F.interpolate(
        image.unsqueeze(0),
        size=(expected_height, expected_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).squeeze(0)


def build_camera(
        image_height: int, image_width: int,
        FoVx: float, FoVy: float,
        R: torch.Tensor, T: torch.Tensor,
        cx: float = None, cy: float = None,
        image_path: str = None, image_mask_path: str = None,
        depth_path: str = None, depth_mask_path: str = None,
        bg_color: Tuple[float, float, float] = (0., 0., 0.),
        device="cuda", custom_data: dict = {}, resize_if_mismatch=default_resize_if_mismatch
):
    R, T = R.to(device=device, dtype=torch.float), T.to(device=device, dtype=torch.float)
    zfar = 100.0
    znear = 0.01
    trans = torch.zeros(3, device=R.device)
    scale = 1.0
    # Pixel coordinates of the principal point. None keeps the image center,
    # which is the previous behavior.
    if cx is None:
        cx = image_width / 2.0
    if cy is None:
        cy = image_height / 2.0
    fx = fov2focal(FoVx, image_width)
    fy = fov2focal(FoVy, image_height)
    K = getK(fx, fy, cx, cy).to(device=device, dtype=torch.float)
    world_view_transform = getWorld2View2(R, T, trans, scale).transpose(0, 1)
    projection_matrix = getProjectionMatrix(
        znear=znear, zfar=zfar, fovX=FoVx, fovY=FoVy,
        image_width=image_width, image_height=image_height, cx=cx, cy=cy,
    ).to(device).transpose(0, 1)
    full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
    camera_center = world_view_transform.inverse()[3, :3]
    quaternion = matrix_to_quaternion(R)
    gt_image = None
    if image_path is not None:
        gt_image = read_image(image_path).to(device)
        if resize_if_mismatch and gt_image.shape[1:] != (image_height, image_width):
            logging.warning(f"gt_image shape {gt_image.shape} does not match expected shape {image_height}x{image_width}, resizing.")
            gt_image = resize_if_mismatch(image=gt_image, expected_height=image_height, expected_width=image_width)
        assert gt_image.shape[1:] == (image_height, image_width), f"gt_image shape {gt_image.shape} does not match expected shape {image_height}x{image_width}"
    gt_image_mask = None
    if image_mask_path is not None:
        if os.path.exists(image_mask_path):
            gt_image_mask = read_image_mask(image_mask_path).to(device)
            if resize_if_mismatch and gt_image_mask.shape != (image_height, image_width):
                logging.warning(f"gt_image_mask shape {gt_image_mask.shape} does not match expected shape {image_height}x{image_width}, resizing.")
                gt_image_mask = resize_if_mismatch(image=gt_image_mask.unsqueeze(0), expected_height=image_height, expected_width=image_width).squeeze(0)
            assert gt_image_mask.shape == (image_height, image_width), f"gt_image_mask shape {gt_image_mask.shape} does not match expected shape {image_height}x{image_width}"
        elif not os.path.exists(image_mask_path):
            logging.warning(f"Image mask path {image_mask_path} does not exist, skipping mask loading.")
    gt_depth = None
    if depth_path is not None:
        if os.path.exists(depth_path):
            gt_depth = read_depth(depth_path).to(device)
            if resize_if_mismatch and gt_depth.shape != (image_height, image_width):
                logging.warning(f"gt_depth shape {gt_depth.shape} does not match expected shape {image_height}x{image_width}, resizing.")
                gt_depth = resize_if_mismatch(image=gt_depth.unsqueeze(0), expected_height=image_height, expected_width=image_width).squeeze(0)
            assert gt_depth.shape == (image_height, image_width), f"gt_depth shape {gt_depth.shape} does not match expected shape {image_height}x{image_width}"
        elif not os.path.exists(depth_path):
            logging.warning(f"Depth path {depth_path} does not exist, skipping depth loading.")
    gt_depth_mask = None
    if depth_mask_path is not None:
        if os.path.exists(depth_mask_path):
            gt_depth_mask = read_depth_mask(depth_mask_path).to(device)
            if resize_if_mismatch and gt_depth_mask.shape != (image_height, image_width):
                logging.warning(f"gt_depth_mask shape {gt_depth_mask.shape} does not match expected shape {image_height}x{image_width}, resizing.")
                gt_depth_mask = resize_if_mismatch(image=gt_depth_mask.unsqueeze(0), expected_height=image_height, expected_width=image_width).squeeze(0)
            assert gt_depth_mask.shape == (image_height, image_width), f"gt_depth_mask shape {gt_depth_mask.shape} does not match expected shape {image_height}x{image_width}"
        elif not os.path.exists(depth_mask_path):
            logging.warning(f"Depth mask path {depth_mask_path} does not exist, skipping depth loading.")
    return Camera(
        # image_height=colmap_camera.image_height, # colmap_camera.image_height is read from cameras.bin, maybe dfferent from the actual image size
        # image_width=colmap_camera.image_width, # colmap_camera.image_width is read from cameras.bin, maybe dfferent from the actual image size
        image_height=image_height, image_width=image_width,
        FoVx=FoVx, FoVy=FoVy,
        K=K, R=R, T=T,
        world_view_transform=world_view_transform,
        projection_matrix=projection_matrix,
        full_proj_transform=full_proj_transform,
        camera_center=camera_center,
        quaternion=quaternion,
        ground_truth_image_path=image_path,
        ground_truth_image=gt_image,
        ground_truth_image_mask_path=image_mask_path,
        ground_truth_image_mask=gt_image_mask,
        ground_truth_depth_path=depth_path,
        ground_truth_depth=gt_depth,
        ground_truth_depth_mask_path=depth_mask_path,
        ground_truth_depth_mask=gt_depth_mask,
        bg_color=torch.tensor(bg_color, dtype=torch.float32, device=device),
        custom_data=custom_data,
    )


def dict2camera(camera_dict, load_mask=True, load_depth=True, device="cuda", custom_data: dict = {}):
    C2W = torch.zeros((4, 4), device=device)
    C2W[:3, 3] = torch.tensor(camera_dict['position'], dtype=torch.float, device=device)
    C2W[:3, :3] = torch.tensor(camera_dict['rotation'], dtype=torch.float, device=device)
    C2W[3, 3] = 1.0
    Rt = torch.linalg.inv(C2W)
    T = Rt[:3, 3]
    R = Rt[:3, :3]
    if load_mask and ('ground_truth_image_mask_path' not in camera_dict or camera_dict['ground_truth_image_mask_path'] is None):
        logging.warning(f"Value of key 'ground_truth_image_mask_path' is not a valid path, skipping mask loading.")
    if load_depth and ('ground_truth_depth_path' not in camera_dict or camera_dict['ground_truth_depth_path'] is None):
        logging.warning(f"Value of key 'ground_truth_depth_path' is not a valid path, skipping depth loading.")
    if load_depth and ('ground_truth_depth_mask_path' not in camera_dict or camera_dict['ground_truth_depth_mask_path'] is None):
        logging.warning(f"Value of key 'ground_truth_depth_mask_path' is not a valid path, skipping depth mask loading.")
    return build_camera(
        image_width=camera_dict['width'],
        image_height=camera_dict['height'],
        FoVx=focal2fov(camera_dict['fx'], camera_dict['width']),
        FoVy=focal2fov(camera_dict['fy'], camera_dict['height']),
        cx=camera_dict.get('cx', camera_dict['width'] / 2.0),
        cy=camera_dict.get('cy', camera_dict['height'] / 2.0),
        R=R,
        T=T,
        image_path=camera_dict['ground_truth_image_path'] if 'ground_truth_image_path' in camera_dict else None,
        image_mask_path=camera_dict['ground_truth_image_mask_path'] if (load_mask and 'ground_truth_image_mask_path' in camera_dict) else None,
        depth_path=camera_dict['ground_truth_depth_path'] if (load_depth and 'ground_truth_depth_path' in camera_dict) else None,
        depth_mask_path=camera_dict['ground_truth_depth_mask_path'] if (load_depth and 'ground_truth_depth_mask_path' in camera_dict) else None,
        device=device,
        custom_data=custom_data,
    )
