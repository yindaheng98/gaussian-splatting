from functools import partial

from gaussian_splatting import GaussianModel, CameraTrainableGaussianModel
from gaussian_splatting.dataset import CameraDataset, TrainableCameraDataset
from .camera_trainable import CameraTrainerWrapper, BaseCameraTrainer
from .densifier import BaseDensificationTrainer, BaseDepthDensifyTrainer
from .opacity_reset import OpacityResetTrainerWrapper
from .sh_lift import SHLiftTrainerWrapper, BaseSHLiftTrainer
from .depth import DepthTrainerWrapper, BaseDepthTrainer
from .normal import NormalTrainerWrapper


# Camera trainer


def DepthCameraTrainer(model: GaussianModel, dataset: TrainableCameraDataset, **configs):
    return DepthTrainerWrapper(BaseCameraTrainer, model, dataset, **configs)


# Densification trainers


def BaseOpacityResetDensificationTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return OpacityResetTrainerWrapper(BaseDensificationTrainer, model, dataset, **configs)


def DepthOpacityResetDensificationTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return DepthTrainerWrapper(BaseOpacityResetDensificationTrainer, model, dataset, **configs)


def BaseOpacityResetDensificationCameraTrainer(model: CameraTrainableGaussianModel, dataset: TrainableCameraDataset, **configs):
    return CameraTrainerWrapper(BaseOpacityResetDensificationTrainer, model, dataset, **configs)


def DepthOpacityResetDensificationCameraTrainer(model: CameraTrainableGaussianModel, dataset: TrainableCameraDataset, **configs):
    return CameraTrainerWrapper(DepthOpacityResetDensificationTrainer, model, dataset, **configs)


def BaseOpacityResetDepthDensifyTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return OpacityResetTrainerWrapper(BaseDepthDensifyTrainer, model, dataset, **configs)


def DepthOpacityResetDepthDensifyTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return DepthTrainerWrapper(BaseOpacityResetDepthDensifyTrainer, model, dataset, **configs)


def BaseOpacityResetDepthDensifyCameraTrainer(model: CameraTrainableGaussianModel, dataset: TrainableCameraDataset, **configs):
    return CameraTrainerWrapper(BaseOpacityResetDepthDensifyTrainer, model, dataset, **configs)


def DepthOpacityResetDepthDensifyCameraTrainer(model: CameraTrainableGaussianModel, dataset: TrainableCameraDataset, **configs):
    return CameraTrainerWrapper(DepthOpacityResetDepthDensifyTrainer, model, dataset, **configs)


# SHLift trainers


def DepthSHLiftTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return DepthTrainerWrapper(BaseSHLiftTrainer, model, dataset, **configs)


def BaseSHLiftCameraTrainer(model: GaussianModel, dataset: TrainableCameraDataset, **configs):
    return SHLiftTrainerWrapper(BaseCameraTrainer, model, dataset, **configs)


def DepthSHLiftCameraTrainer(model: GaussianModel, dataset: TrainableCameraDataset, **configs):
    return SHLiftTrainerWrapper(DepthCameraTrainer, model, dataset, **configs)


def DepthSHLiftOpacityResetDensificationTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return SHLiftTrainerWrapper(DepthOpacityResetDensificationTrainer, model, dataset, **configs)


def BaseSHLiftOpacityResetDensificationTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return SHLiftTrainerWrapper(BaseOpacityResetDensificationTrainer, model, dataset, **configs)


def DepthSHLiftOpacityResetDensificationCameraTrainer(model: GaussianModel, dataset: TrainableCameraDataset, **configs):
    return SHLiftTrainerWrapper(DepthOpacityResetDensificationCameraTrainer, model, dataset, **configs)


def BaseSHLiftOpacityResetDensificationCameraTrainer(model: GaussianModel, dataset: TrainableCameraDataset, **configs):
    return SHLiftTrainerWrapper(BaseOpacityResetDensificationCameraTrainer, model, dataset, **configs)


def DepthSHLiftOpacityResetDepthDensifyTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return SHLiftTrainerWrapper(DepthOpacityResetDepthDensifyTrainer, model, dataset, **configs)


def BaseSHLiftOpacityResetDepthDensifyTrainer(model: GaussianModel, dataset: CameraDataset, **configs):
    return SHLiftTrainerWrapper(BaseOpacityResetDepthDensifyTrainer, model, dataset, **configs)


def DepthSHLiftOpacityResetDepthDensifyCameraTrainer(model: GaussianModel, dataset: TrainableCameraDataset, **configs):
    return SHLiftTrainerWrapper(DepthOpacityResetDepthDensifyCameraTrainer, model, dataset, **configs)


def BaseSHLiftOpacityResetDepthDensifyCameraTrainer(model: GaussianModel, dataset: TrainableCameraDataset, **configs):
    return SHLiftTrainerWrapper(BaseOpacityResetDepthDensifyCameraTrainer, model, dataset, **configs)


# Aliases for default trainers
Trainer = BaseDepthTrainer
CameraTrainer = DepthCameraTrainer
OpacityResetDensificationTrainer = DepthOpacityResetDensificationTrainer
OpacityResetDensificationCameraTrainer = DepthOpacityResetDensificationCameraTrainer
SHLiftTrainer = DepthSHLiftTrainer
SHLiftCameraTrainer = DepthSHLiftCameraTrainer
SHLiftOpacityResetDensificationTrainer = DepthSHLiftOpacityResetDensificationTrainer
SHLiftOpacityResetDensificationCameraTrainer = DepthSHLiftOpacityResetDensificationCameraTrainer
OpacityResetDepthDensifyTrainer = DepthOpacityResetDepthDensifyTrainer
OpacityResetDepthDensifyCameraTrainer = DepthOpacityResetDepthDensifyCameraTrainer
SHLiftOpacityResetDepthDensifyTrainer = DepthSHLiftOpacityResetDepthDensifyTrainer
SHLiftOpacityResetDepthDensifyCameraTrainer = DepthSHLiftOpacityResetDepthDensifyCameraTrainer


# 2DGS normal consistency and depth distortion trainers
NormalTrainer = partial(NormalTrainerWrapper, Trainer)
NormalCameraTrainer = partial(NormalTrainerWrapper, CameraTrainer)
NormalOpacityResetDensificationTrainer = partial(NormalTrainerWrapper, OpacityResetDensificationTrainer)
NormalOpacityResetDensificationCameraTrainer = partial(NormalTrainerWrapper, OpacityResetDensificationCameraTrainer)
NormalSHLiftTrainer = partial(NormalTrainerWrapper, SHLiftTrainer)
NormalSHLiftCameraTrainer = partial(NormalTrainerWrapper, SHLiftCameraTrainer)
NormalSHLiftOpacityResetDensificationTrainer = partial(NormalTrainerWrapper, SHLiftOpacityResetDensificationTrainer)
NormalSHLiftOpacityResetDensificationCameraTrainer = partial(NormalTrainerWrapper, SHLiftOpacityResetDensificationCameraTrainer)
NormalOpacityResetDepthDensifyTrainer = partial(NormalTrainerWrapper, OpacityResetDepthDensifyTrainer)
NormalOpacityResetDepthDensifyCameraTrainer = partial(NormalTrainerWrapper, OpacityResetDepthDensifyCameraTrainer)
NormalSHLiftOpacityResetDepthDensifyTrainer = partial(NormalTrainerWrapper, SHLiftOpacityResetDepthDensifyTrainer)
NormalSHLiftOpacityResetDepthDensifyCameraTrainer = partial(NormalTrainerWrapper, SHLiftOpacityResetDepthDensifyCameraTrainer)


__all__ = [
    "BaseOpacityResetDensificationTrainer",
    "BaseOpacityResetDensificationCameraTrainer",
    "BaseSHLiftCameraTrainer",
    "BaseSHLiftOpacityResetDensificationTrainer",
    "BaseSHLiftOpacityResetDensificationCameraTrainer",

    "Trainer",
    "CameraTrainer",
    "OpacityResetDensificationTrainer",
    "OpacityResetDensificationCameraTrainer",
    "SHLiftTrainer",
    "SHLiftCameraTrainer",
    "SHLiftOpacityResetDensificationTrainer",
    "SHLiftOpacityResetDensificationCameraTrainer",

    "NormalTrainer",
    "NormalCameraTrainer",
    "NormalOpacityResetDensificationTrainer",
    "NormalOpacityResetDensificationCameraTrainer",
    "NormalSHLiftTrainer",
    "NormalSHLiftCameraTrainer",
    "NormalSHLiftOpacityResetDensificationTrainer",
    "NormalSHLiftOpacityResetDensificationCameraTrainer",

    "BaseOpacityResetDepthDensifyTrainer",
    "BaseOpacityResetDepthDensifyCameraTrainer",
    "BaseSHLiftOpacityResetDepthDensifyTrainer",
    "BaseSHLiftOpacityResetDepthDensifyCameraTrainer",
    "OpacityResetDepthDensifyTrainer",
    "OpacityResetDepthDensifyCameraTrainer",
    "SHLiftOpacityResetDepthDensifyTrainer",
    "SHLiftOpacityResetDepthDensifyCameraTrainer",
    "NormalOpacityResetDepthDensifyTrainer",
    "NormalOpacityResetDepthDensifyCameraTrainer",
    "NormalSHLiftOpacityResetDepthDensifyTrainer",
    "NormalSHLiftOpacityResetDepthDensifyCameraTrainer",
]
