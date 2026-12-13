import json
from typing import List
from gaussian_splatting import Camera
import torch
import torch.nn as nn

from gaussian_splatting.camera import camera2dict
from gaussian_splatting.utils import normalize_quaternion, quaternion_to_matrix
from .dataset import CameraDataset
from .exposure import exposure_postprocess
from .json import JSONCameraDataset


class TrainableCameraDataset(CameraDataset):

    def __init__(self, cameras: CameraDataset, exposures: List[torch.Tensor] = []):
        super().__init__()
        self.cameras = cameras
        # One pass. Another `for camera in cameras` reloads every view when cache_size <= 0.
        quaternions = []
        Ts = []
        for camera in cameras:
            quaternions.append(camera.quaternion)
            Ts.append(camera.T)
        self.quaternions = nn.Parameter(torch.stack(quaternions))
        self.Ts = nn.Parameter(torch.stack(Ts))
        self.exposures = nn.Parameter(torch.eye(3, 4, device=self.Ts.device).repeat(self.Ts.shape[0], 1, 1))
        if len(exposures) > 0:
            assert len(exposures) == len(cameras), "Number of exposures must match number of cameras"
            with torch.no_grad():
                for idx, exposure in enumerate(exposures):
                    self.exposures[idx, ...] = exposure.to(self.exposures.device)

    def __len__(self):
        return len(self.cameras)

    def __getitem__(self, idx) -> Camera:
        viewpoint_camera: Camera = self.cameras[idx]
        rel_w2c = torch.eye(4, device=self.quaternions.device)
        quaternion = normalize_quaternion(self.quaternions[idx, ...].unsqueeze(0)).squeeze(0)
        rel_w2c[:3, :3] = quaternion_to_matrix(quaternion)
        rel_w2c[:3, 3] = self.Ts[idx, ...]

        # use the computed camera matrices rather than the ones from the dataset
        w2c = rel_w2c.T
        projmatrix = (
            w2c.unsqueeze(0).bmm(viewpoint_camera.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        campos = w2c.inverse()[3, :3]

        return viewpoint_camera._replace(
            R=rel_w2c[:3, :3],
            world_view_transform=w2c,
            full_proj_transform=projmatrix,
            camera_center=campos,
            quaternion=quaternion,
            T=self.Ts[idx, ...],
            postprocess=exposure_postprocess,
            custom_data={
                **viewpoint_camera.custom_data,
                'exposures': self.exposures[idx, ...]
            },
        )

    def to(self, device):
        self.cameras = self.cameras.to(device)
        self.quaternions = nn.Parameter(self.quaternions.to(device))
        self.Ts = nn.Parameter(self.Ts.to(device))
        self.exposures = nn.Parameter(self.exposures.to(device))
        return self

    def save_cameras(self, path):
        cameras = [{
            **camera2dict(self[idx], idx),
            "exposure": self.exposures[idx, ...].detach().tolist(),
        } for idx in range(len(self))]
        with open(path, 'w') as f:
            json.dump(cameras, f, indent=2)

    @classmethod
    def from_json(cls, path, load_mask=True, load_depth=True, cache_size: int = 2 ** 16):
        cameras = JSONCameraDataset(path, load_mask=load_mask, load_depth=load_depth, cache_size=cache_size)
        exposures = [(torch.tensor(camera['exposure'], dtype=torch.float) if 'exposure' in camera else torch.eye(3, 4)) for camera in cameras.camera_specs]
        return cls(cameras, exposures)
