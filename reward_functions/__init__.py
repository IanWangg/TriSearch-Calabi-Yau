"""Registry for triangulation training rewards and evaluation objectives."""

from typing import Callable, Literal

from reward_functions.common import Reward
from reward_functions.min_tri import MinTriangulationReward
from reward_functions.max_tri import MaxTriangulationReward
from reward_functions.max_cy_volume import MaxCYVolumeReward
from reward_functions.max_kcup import MaxKcupReward
from reward_functions.max_lightest_axion_f import MaxLightestAxionFReward
from reward_functions.max_lightest_axion_wgc import (
    MaxLightestAxionWGCReward,
    MaxWGCMaxSFReward,
    MaxWGCSpectralReward,
)
from reward_functions.max_toric_cy_volume import MaxToricCYVolumeReward
from reward_functions.min_mori_cap import MORI_CAP_BACKENDS, MinMoriCapReward

Goal = Literal["min", "max"]
SUPPORTED_REWARDS = (
    "min_tri",
    "max_tri",
    "max_cy_volume",
    "max_kcup",
    "max_lightest_axion_f",
    "max_lightest_axion_wgc",
    "max_wgc_max_sf",
    "max_wgc_spectral",
    "max_toric_cy_volume",
    "min_mori_cap",
)
CY_VOLUME_REWARD_TRANSFORMS = MaxCYVolumeReward.supported_transforms


def _normalize_reward_name(name: str) -> str:
    return str(name).strip().lower()


def _validate_reward_name(name: str) -> str:
    normalized = _normalize_reward_name(name)
    if normalized not in SUPPORTED_REWARDS:
        raise ValueError(
            f"Unknown reward function '{name}'. "
            f"Available options: {', '.join(SUPPORTED_REWARDS)}"
        )
    return normalized


def get_reward(name: str, *, cy_volume_reward_transform: str = "raw",
               mori_cap_backend: str = "cytools") -> Reward:
    normalized = _validate_reward_name(name)
    if mori_cap_backend not in MORI_CAP_BACKENDS:
        raise ValueError(f"Unknown Mori cap backend {mori_cap_backend!r}; expected {MORI_CAP_BACKENDS}.")
    if normalized != "min_mori_cap" and mori_cap_backend != "cytools":
        raise ValueError("mori_cap_backend is only valid with the min_mori_cap reward.")
    resolved_transform = str(cy_volume_reward_transform).strip().lower()
    if normalized != "max_cy_volume" and resolved_transform != "raw":
        raise ValueError(
            "cy_volume_reward_transform is only valid with the max_cy_volume reward."
        )
    if normalized == "min_tri":
        return MinTriangulationReward()
    if normalized == "max_tri":
        return MaxTriangulationReward()
    if normalized == "max_cy_volume":
        return MaxCYVolumeReward(transform=resolved_transform)
    if normalized == "max_kcup":
        return MaxKcupReward()
    if normalized == "max_lightest_axion_f":
        return MaxLightestAxionFReward()
    if normalized == "max_lightest_axion_wgc":
        return MaxLightestAxionWGCReward()
    if normalized == "max_wgc_max_sf":
        return MaxWGCMaxSFReward()
    if normalized == "max_wgc_spectral":
        return MaxWGCSpectralReward()
    if normalized == "max_toric_cy_volume":
        return MaxToricCYVolumeReward()
    if normalized == "min_mori_cap":
        return MinMoriCapReward(backend=mori_cap_backend)
    raise AssertionError(f"Unhandled reward function '{normalized}'.")


def get_objective(name: str, *, reward: Reward | None = None) -> Callable:
    normalized = _validate_reward_name(name)
    if normalized == "min_tri":
        return lambda state: float(len(state.simplices))
    if normalized == "max_tri":
        return lambda state: float(len(state.simplices))
    if normalized == "max_cy_volume":
        volume_reward = reward if reward is not None else MaxCYVolumeReward()
        if not isinstance(volume_reward, MaxCYVolumeReward):
            raise TypeError(
                "max_cy_volume objective requires a MaxCYVolumeReward instance."
            )
        return volume_reward.metric
    if normalized == "max_kcup":
        kcup_reward = reward if reward is not None else MaxKcupReward()
        if not isinstance(kcup_reward, MaxKcupReward):
            raise TypeError("max_kcup objective requires a MaxKcupReward instance.")
        return kcup_reward.metric
    if normalized == "max_lightest_axion_f":
        axion_reward = reward if reward is not None else MaxLightestAxionFReward()
        if not isinstance(axion_reward, MaxLightestAxionFReward):
            raise TypeError(
                "max_lightest_axion_f objective requires a MaxLightestAxionFReward instance."
            )
        return axion_reward.metric
    if normalized == "max_lightest_axion_wgc":
        wgc_reward = reward if reward is not None else MaxLightestAxionWGCReward()
        if not isinstance(wgc_reward, MaxLightestAxionWGCReward):
            raise TypeError(
                "max_lightest_axion_wgc objective requires a MaxLightestAxionWGCReward instance."
            )
        return wgc_reward.metric
    if normalized == "max_wgc_max_sf":
        wgc_reward = reward if reward is not None else MaxWGCMaxSFReward()
        if not isinstance(wgc_reward, MaxWGCMaxSFReward):
            raise TypeError("max_wgc_max_sf objective requires a MaxWGCMaxSFReward instance.")
        return wgc_reward.metric
    if normalized == "max_wgc_spectral":
        wgc_reward = reward if reward is not None else MaxWGCSpectralReward()
        if not isinstance(wgc_reward, MaxWGCSpectralReward):
            raise TypeError("max_wgc_spectral objective requires a MaxWGCSpectralReward instance.")
        return wgc_reward.metric
    if normalized == "max_toric_cy_volume":
        volume_reward = reward if reward is not None else MaxToricCYVolumeReward()
        if not isinstance(volume_reward, MaxToricCYVolumeReward):
            raise TypeError(
                "max_toric_cy_volume objective requires a "
                "MaxToricCYVolumeReward instance."
            )
        return volume_reward.metric
    if normalized == "min_mori_cap":
        mori_reward = reward if reward is not None else MinMoriCapReward()
        if not isinstance(mori_reward, MinMoriCapReward):
            raise TypeError("min_mori_cap objective requires a MinMoriCapReward instance.")
        return mori_reward.metric
    raise AssertionError(f"Unhandled objective '{normalized}'.")


def infer_goal(name: str) -> Goal:
    normalized = _validate_reward_name(name)
    if "min_" in normalized:
        return "min"
    if "max_" in normalized:
        return "max"
    raise AssertionError(f"Unhandled objective goal '{normalized}'.")
