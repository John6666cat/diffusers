# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch

from ..utils import logging
from ..utils.torch_utils import unwrap_module
from ._helpers import TransformerBlockMetadata, TransformerBlockRegistry
from .hooks import BaseState, HookRegistry, ModelHook, StateManager


logger = logging.get_logger(__name__)

_SPECTRUM_DENOISER_HOOK = "spectrum_cache_denoiser"
_SPECTRUM_HEAD_BLOCK_HOOK = "spectrum_cache_head_block"
_SPECTRUM_BLOCK_HOOK = "spectrum_cache_block"
_SPECTRUM_QWEN_HEAD_BLOCK_HOOK = "spectrum_cache_qwen_head_block"
_SPECTRUM_QWEN_BLOCK_HOOK = "spectrum_cache_qwen_block"
_SPECTRUM_UNET_FEATURE_HOOK = "spectrum_cache_unet_feature"
_SPECTRUM_COSMOS_FEATURE_HOOK = "spectrum_cache_cosmos_feature"
_SPECTRUM_FLUX3_FEATURE_HOOK = "spectrum_cache_flux3_feature"
_SPECTRUM_FLUX2_FEATURE_HOOK = "spectrum_cache_flux2_feature"
_NETAYUME_QUALIFIED_SCHEDULES = (
    (15, 20, 23, 25, 27, 36),
    (15, 18, 20, 22, 24, 26, 28, 30, 36),
    (
        10, 11, 13, 14, 15, 16, 17, 19, 20, 21,
        22, 23, 25, 26, 27, 28, 29, 31, 32, 33,
        34, 35, 37, 38, 39, 40, 41, 43, 44, 45,
    ),
)
_PONY_V7_QUALIFIED_SCHEDULES = (
    (20,),
    (17, 19, 21, 23),
    (13, 15, 17, 19, 21, 23, 25, 27),
)


def _spectrum_retime_qualified_mask(
    anchor_steps: tuple[int, ...], anchor_n: int, num_inference_steps: int
) -> tuple[int, ...]:
    """Resample a qualified anchor decision mask by nearest denoising-step midpoint.

    Integer midpoint mapping preserves the anchor bit-for-bit, with no dependence
    on float rounding; non-anchor masks are only research candidates.
    """
    anchors = frozenset(anchor_steps)
    return tuple(
        step for step in range(num_inference_steps)
        if ((2 * step + 1) * anchor_n) // (2 * num_inference_steps) in anchors
    )


def _spectrum_guard_unreviewed_retime(
    forecast_steps: tuple[int, ...], num_inference_steps: int, max_run: int
) -> tuple[int, ...]:
    """Protect early, tail and long forecast runs outside historical N ranges."""
    if num_inference_steps <= 11:
        return ()
    candidates = frozenset(forecast_steps)
    safe = []
    run = 0
    for step in range(num_inference_steps):
        if 3 <= step < num_inference_steps - 2 and step in candidates and run < max_run:
            safe.append(step)
            run += 1
        else:
            run = 0
    return tuple(safe)


_UNET_RESIDUAL_ARGUMENTS = (
    "down_block_additional_residuals",
    "mid_block_additional_residual",
    "down_intrablock_additional_residuals",
)


@dataclass
class SpectrumCacheConfig:
    """Configuration for SPECTRUM cache on supported denoisers.

    SPECTRUM predicts the final image-stream transformer feature on selected denoising steps and skips the expensive
    transformer blocks on those prediction steps. The default schedule targets 50 denoising steps for FLUX.1.

    Args:
        num_inference_steps (`int`, defaults to `50`):
            Expected denoising-step count for the configured refresh schedule. The default profile has been evaluated at
            50 steps. Other values are experimental.
        warmup_steps (`int`, defaults to `5`):
            Number of initial full-compute steps used to establish feature history.
        window_size (`float`, defaults to `2.0`):
            Initial adaptive refresh-window size.
        flex_window (`float`, defaults to `0.75`):
            Amount added to the adaptive refresh window after each refresh.
        degree (`int`, defaults to `4`):
            Degree of the Chebyshev polynomial used by the spectral forecaster.
        ridge_lambda (`float`, defaults to `0.1`):
            Ridge regularization coefficient used by the forecaster fit.
        blend_w (`float`, defaults to `0.5`):
            Blend weight for the spectral prediction. `1.0` is pure spectral prediction; lower values mix in the local
            first-order extrapolation.
        history_limit (`int`, defaults to `100`):
            Maximum number of full-compute feature snapshots retained per cache context.
        predictor_backend (`str`, defaults to `"dense"`):
            Forecaster evaluation backend. `"dense"` retains the qualified coefficient-tensor reference path;
            `"chunked"` materializes coefficients only in fixed chunks with near-zero retained coefficient state;
            `"bounded"` retains at most a bounded contiguous native coefficient slab and evaluates the uncached suffix
            in chunks, preserving the current low-precision coefficient-quantization boundary.
            `"fp32_weighted"` is an experimental, opt-in history-weighted FP32 evaluation with a final dtype cast.
        predictor_cache_bytes (`int`, defaults to `67108864`):
            Maximum native coefficient bytes retained by the `"bounded"` backend.
        predictor_chunk_size (`int`, defaults to `1048576`):
            Feature elements per temporary coefficient chunk while building the bounded slab and evaluating its suffix.
        coordinate_policy (`str`, defaults to `"legacy_fixed_max"`):
            Coordinate mapping used by the spectral predictor. `"legacy_fixed_max"` preserves the historical
            `coordinate_max` mapping. `"runtime_index_normalized"` maps logical denoising-step indices over the
            configured runtime step count so index 0 maps to -1 and index `N-1` maps to +1.
            `"runtime_horizon_normalized"` maps index `i` as `2*i/N - 1`; opt-in factories that select it carry
            their own route-specific qualification bounds.
        coordinate_max (`float`, defaults to `50.0`):
            Maximum coordinate used by `"legacy_fixed_max"`. Existing qualified profiles remain pinned to their
            historical value until separately requalified.
        tail_actual_steps (`int`, defaults to `0`):
            Number of final denoising steps forced to full compute. This is a generic quality guard; the default `0`
            preserves the source-faithful refresh schedule.
        max_consecutive_forecast_steps (`int`, *optional*):
            Maximum forecast-run length for the adaptive schedule. Longer runs are compiled before inference by
            promoting the midpoint of each overlong run to real compute until the limit is satisfied. The default
            `None` preserves every existing qualified schedule. This guard cannot be combined with an explicit
            `forecast_step_indices` schedule.
        forecast_step_indices (`tuple[int, ...]`, *optional*):
            Explicit denoising-step indices to forecast. When provided, these indices replace the adaptive refresh
            schedule while preserving all forecaster settings. This is useful for route-qualified sparse schedules.
        denoiser_call_topology (`str`, defaults to `"auto"`):
            Denoiser-call topology used by route-specific adapters. `"single"` means one denoiser forward per logical
            denoising step. `"paired_cfg"` means two sequential CFG forwards share one logical step and one cache
            context. `"auto"` preserves historical route inference for backward compatibility. The explicit topology
            marker is currently consumed by the Krea 2 adapter so variable-step Raw qualification does not depend on a
            fixed step count.
        allow_unet_controlnet_residuals (`bool`, defaults to `False`):
            Explicitly allow classic UNet ControlNet residual pairs (`down_block_additional_residuals` together with
            `mid_block_additional_residual`) to use SPECTRUM. The default remains fail-closed.
        allow_unet_t2i_adapter_residuals (`bool`, defaults to `False`):
            Explicitly allow T2I-Adapter intrablock residuals (`down_intrablock_additional_residuals`) to use SPECTRUM.
            The default remains fail-closed and latches bypass for the rest of the denoising run.
        allow_unet_ip_adapter_image_embeds (`bool`, defaults to `False`):
            Explicitly allow IP-Adapter image embeddings carried in `added_cond_kwargs["image_embeds"]` to use SPECTRUM.
            The default remains fail-closed. Mixed special conditioning paths remain fail-closed even when their
            individual opt-ins are enabled. Autograd and non-default PEFT scale also remain fail-closed.
        allow_flux3_image_conditioned (`bool`, defaults to `False`):
            Opt in to experimental pre-encoded reference-image tokens on the FLUX.3 Base path. The default
            preserves bypass of every image-conditioned denoising call. Not valid for distilled flow-map models.
        allow_flux3_distilled (`bool`, defaults to `False`):
            Experimental step-distilled FLUX.3 T2I opt-in. Requires native step context and
            target_timestep, and preserves target-step output modulation. Default is disabled.
        allow_flux3_distilled_image_conditioned (`bool`, defaults to `False`):
            Separately opt in to experimental distilled reference-image conditioning. Requires
            `allow_flux3_distilled=True`; without it, distilled models remain disabled. The
            default keeps every distilled I2I call on the original full-compute path.
        cosmos_runtime_state_callback (`Callable`, *optional*):
            Legacy runtime-state fallback for the Anima / `CosmosTransformer3DModel` adapter when the pipeline does
            not provide a complete native `CacheContext`. Native contexts are preferred. The legacy callback must
            return a mapping containing `step`, `num_inference_steps`, `num_conditions`, and `label` (`"cond"` or
            `"uncond"`), and may return `dynamic_conditioning=True` for sticky fail-closed behavior.
        allow_flux1_variable_n (`bool`, defaults to `False`):
            Research-only FLUX.1-dev N1–80 integer-step opt-in. N1–11 always compute;
            the original N50 route and historical N40–60 candidates stay unchanged.
        allow_netayume_variable_n (`bool`, defaults to `False`):
            Research-only Neta Yume / Lumina2 N1–80 paired-CFG masks.
        allow_pony_v7_variable_n (`bool`, defaults to `False`):
            Research-only Pony V7 / AuraFlow N1–80 single-forward masks.
        allow_sd35_variable_n (`bool`, defaults to `False`):
            Research-only opt-in for SD3.5 Large/Medium N20–40 step profiles. The historical N28 P13 factory is unchanged.
        allow_sd35_large_relayout_n (`bool`, defaults to `False`):
            Research-only SD3.5 Large integer-N1–80 opt-in. The six Owner-reviewed
            N20/24/28/32/40/48 masks are unchanged; N1–19 remains full real compute.
            Forecasts at other N are VISUAL_QUALITY_UNREVIEWED.
        allow_sd35_medium_continuous_n (`bool`, defaults to `False`):
            Research-only Medium positive-integer-N opt-in. N12/16 SPARSE, N28
            BASELINE, N48 exploratory masks are unchanged. Unreviewed N12–80 may
            forecast; N1–11 and N81+ run full REAL_COMPUTE. No quality inference.
        allow_krea2_raw_variable_n (`bool`, defaults to `False`):
            Research-only opt-in for Krea 2 Raw N1–80 paired-CFG profiles. N40–60
            retains its original masks, and the N52 explicit-mask route is unchanged.
            Only N40/52/60 have previous, narrowly scoped Owner visual review;
            all other N values are VISUAL_QUALITY_UNREVIEWED.
        sdxl_euler_continuous_n_candidate (`bool`, defaults to `False`):
            Marks a separate, experimental positive-integer-N SDXL Euler route.
            It requires ``sdxl_euler_post_grid_strict`` and the exact factory profile;
            the pre-existing 24/32-step strict profiles are unaffected. An N
            supported by the scheduler is not automatically quality-qualified.
        sd15_euler_continuous_n_candidate (`bool`, defaults to `False`):
            Explicit research opt-in to SD1.5 Euler integer-N masks, enforced by
            the paired SD1.5 pipeline post-grid gate. It does not broaden the
            previously qualified discrete ``for_sd15_variable`` route.

    Note:
        The default 50-step profile computes transformer blocks at steps
        `[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 31, 38, 46]`, i.e. 14 real transformer evaluations.
        It is not intended as a lossless/transparent guarantee at every resolution.
    """

    num_inference_steps: int = 50
    warmup_steps: int = 5
    window_size: float = 2.0
    flex_window: float = 0.75
    degree: int = 4
    ridge_lambda: float = 0.1
    blend_w: float = 0.5
    history_limit: int = 100
    predictor_backend: str = "dense"
    predictor_cache_bytes: int = 67_108_864
    predictor_chunk_size: int = 1_048_576
    coordinate_policy: str = "legacy_fixed_max"
    coordinate_max: float = 50.0
    tail_actual_steps: int = 0
    max_consecutive_forecast_steps: int | None = None
    forecast_step_indices: tuple[int, ...] | None = None
    denoiser_call_topology: str = "auto"
    sdxl_euler_post_grid_strict: bool = False
    sdxl_euler_continuous_n_candidate: bool = False
    allow_unet_controlnet_residuals: bool = False
    allow_unet_t2i_adapter_residuals: bool = False
    allow_unet_ip_adapter_image_embeds: bool = False
    allow_flux3_image_conditioned: bool = False
    allow_flux3_distilled: bool = False
    allow_flux3_distilled_image_conditioned: bool = False
    cosmos_runtime_state_callback: Callable[[], Mapping[str, Any]] | None = None
    allow_flux1_variable_n: bool = False
    allow_netayume_variable_n: bool = False
    allow_pony_v7_variable_n: bool = False
    allow_sd35_variable_n: bool = False
    allow_sd35_large_relayout_n: bool = False
    allow_sd35_medium_continuous_n: bool = False
    allow_krea2_raw_variable_n: bool = False
    sd15_euler_continuous_n_candidate: bool = False

    # Only the SD Euler v0.3 subtype serializes the opt-in marker.
    euler_placement_v03 = False

    @classmethod

    def for_sdxl(
        cls,
        num_inference_steps: int = 24,
        *,
        conservative: bool = False,
        pag: bool = False,
    ) -> "SpectrumCacheConfig":
        """Build the route-qualified SDXL UNet profile used by this fork.

        The standard profile uses ``warmup=6 / window=2.0 / flex=0.75 / tail=3`` with
        ``degree=4 / ridge=0.1 / blend=0.60``. ``conservative=True`` selects the
        separately qualified ``warmup=5 / flex=0.25`` quality-oriented alternate.
        PAG routes use the standard coefficients with ``warmup=8``.

        ``conservative`` and ``pag`` are intentionally mutually exclusive because the
        conservative PAG combination has not been qualified.
        """
        if conservative and pag:
            raise ValueError("conservative and pag SDXL SPECTRUM profiles cannot be combined")

        warmup_steps = 8 if pag else (5 if conservative else 6)
        flex_window = 0.25 if conservative else 0.75
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=warmup_steps,
            window_size=2.0,
            flex_window=flex_window,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.60,
            coordinate_policy="legacy_fixed_max",
            coordinate_max=50.0,
            tail_actual_steps=3,
        )


    @classmethod
    def for_sdxl_variable(
        cls, num_inference_steps: int = 24, *, strict_post_grid: bool = False
    ) -> "SpectrumCacheConfig":
        """Build the opt-in ordinary SDXL variable-step Euler profile.

        This profile retains the ordinary SDXL predictor coefficients while using
        ``runtime_index_normalized`` coordinates and a measured max-three consecutive
        forecast guard. The guard is compiled from the actual configured logical-step
        count and only promotes real forwards; it never adds forecast positions.

        Supported Euler step counts are 16/24/28/32/36/40. Step 20 is a
        schedule-identity control rather than a forecast-eligible profile.
        Other schedulers, PAG, conservative mode, distilled/few-step routes,
        and other step counts are outside this profile's supported scope.

        The existing :meth:`for_sdxl` profile retains its coordinate policy.
        ``strict_post_grid`` is an opt-in SDXL text2img Euler ingress+grid guard;
        the default leaves existing source behavior unchanged.
        """
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=6,
            window_size=2.0,
            flex_window=0.75,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.60,
            coordinate_policy="runtime_index_normalized",
            coordinate_max=50.0,
            tail_actual_steps=3,
            max_consecutive_forecast_steps=3,
            sdxl_euler_post_grid_strict=strict_post_grid,
        )

    @classmethod
    def for_sd15_placement_v03(cls, sigmas) -> "SpectrumCacheConfig":
        """Opt in to SD15 Euler placement v0.3 for N in (20, 24, 36).

        Pass scheduler.sigmas after set_timesteps, including the final zero.
        Use only with the paired pipeline and its ordinary Euler grid.
        """
        from .spectrum_placement import SD15, forecast_indices

        indices = forecast_indices(sigmas, SD15)
        config = _EulerPlacementV03Config.for_sd15_continuous_n(len(sigmas) - 1)
        return replace(config, max_consecutive_forecast_steps=None, forecast_step_indices=indices)

    @classmethod
    def for_sdxl_placement_v03(cls, sigmas) -> "SpectrumCacheConfig":
        """Opt in to SDXL Euler placement v0.3 for N in (20, 24, 28, 36).

        Pass scheduler.sigmas after set_timesteps, including the final zero.
        Use only with the paired pipeline and its ordinary Euler grid.
        """
        from .spectrum_placement import SDXL, forecast_indices

        indices = forecast_indices(sigmas, SDXL)
        config = _EulerPlacementV03Config.for_sdxl_continuous_n(len(sigmas) - 1)
        return replace(config, max_consecutive_forecast_steps=None, forecast_step_indices=indices)

    @classmethod
    def for_sdxl_continuous_n(cls, num_inference_steps: int = 24) -> "SpectrumCacheConfig":
        """Experimental, explicit-opt-in SDXL text2img Euler integer-N profile.

        This factory accepts any positive integer N supported by the runtime
        Euler scheduler. It does not impose an arbitrary low/high-step cutoff.
        N20 keeps its historical all-real identity control. At N<=9 the six-step
        warmup and three-step tail leave no forecastable steps, so those runs
        are deliberately full-compute rather than forced sparse predictions.
        The baseline retains the normalized predictor, maximum-three forecast
        guard, and fixed warmup/tail. For N1-80, restore the earliest forecasts to
        real compute, with a count of 9% of N (rounded half up, leaving at least one forecast).
        The separate strict N24/N32 factory remains unchanged.

        The paired SDXL pipeline gate checks the actual post-grid scheduler,
        runtime N, configuration, dtype, and supported request shape before
        enabling forecasts. This explicit opt-in is an *unqualified research
        candidate*, not a quality or production approval at arbitrary N.
        """
        if type(num_inference_steps) is not int or num_inference_steps < 1:
            raise ValueError("SDXL continuous N requires a positive integer.")
        # The legacy profile requires tail_actual_steps <= N; for N=1/2
        # construct the same coefficients first and safely shorten the tail.
        config = cls.for_sdxl_variable(max(num_inference_steps, 3), strict_post_grid=True)
        if num_inference_steps < 3:
            config = replace(config, num_inference_steps=num_inference_steps, tail_actual_steps=num_inference_steps)
        if num_inference_steps <= 9 or num_inference_steps == 20:
            config = replace(config, max_consecutive_forecast_steps=None, forecast_step_indices=())
        config = config._with_early_forecast_protection(9)
        return replace(config, sdxl_euler_continuous_n_candidate=True)

    def _with_early_forecast_protection(self, rate_percent: int) -> "SpectrumCacheConfig":
        """Protect the earliest forecasts of an unprotected continuous-N baseline."""
        n = self.num_inference_steps
        if n > 80:
            return self
        schedule = SpectrumSchedule(self)
        forecast = tuple(step for step in range(n) if not schedule.decide(step))
        if len(forecast) <= 1:
            return self
        protected_count = min(len(forecast) - 1, (rate_percent * n + 50) // 100)
        return replace(self, max_consecutive_forecast_steps=None, forecast_step_indices=forecast[protected_count:])

    @classmethod
    def for_sd15(cls, num_inference_steps: int = 20) -> "SpectrumCacheConfig":
        """Build the ordinary route-qualified SD1.5 UNet profile used by this fork.

        The profile is ``warmup=6 / window=2.0 / flex=0.75 / tail=3`` with
        ``degree=4 / ridge=0.05 / blend=0.55``.

        This preset records the qualified ordinary SD1.5 route profile. It does not
        imply universal quality portability across every scheduler, prompt, seed, or
        low-step regime.
        """
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=6,
            window_size=2.0,
            flex_window=0.75,
            degree=4,
            ridge_lambda=0.05,
            blend_w=0.55,
            coordinate_policy="legacy_fixed_max",
            coordinate_max=50.0,
            tail_actual_steps=3,
        )


    @classmethod
    def for_sd15_variable(cls, num_inference_steps: int = 20) -> "SpectrumCacheConfig":
        """Build the opt-in ordinary SD1.5 variable-step Euler profile.

        This profile uses a fixed path-aware forecast schedule for ordinary SD1.5
        Euler.
        The historical ``legacy_fixed_max`` predictor coordinate is preserved.

        Supported denoiser-call counts are 20/24/28/32/36/40. The 40-step
        profile uses a shorter history and lower-degree predictor. Other
        supported step counts retain the existing SD1.5 coefficients.

        Other schedulers, step counts, distilled/few-step routes, and special
        conditioning paths are outside this profile's supported scope.
        The existing :meth:`for_sd15` profile remains unchanged.
        """
        forecast_steps_by_count = {
            20: (8, 10, 12, 13, 15, 16),
            24: (6, 8, 10, 11, 13, 14, 15, 17, 18, 20),
            28: (6, 8, 10, 11, 13, 15, 17, 19, 20, 22, 23, 24),
            32: (6, 8, 10, 11, 13, 14, 15, 17, 19, 20, 22, 23, 24, 25, 27, 28),
            36: (6, 8, 10, 11, 13, 15, 17, 18, 20, 22, 23, 25, 27, 29, 30, 31),
            40: (6, 8, 10, 11, 13, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 31, 33, 34, 35, 36),
        }
        if num_inference_steps not in forecast_steps_by_count:
            raise ValueError(
                "for_sd15_variable is qualified only for Euler runs with "
                "num_inference_steps in {20, 24, 28, 32, 36, 40}"
            )

        predictor = (
            {"history_limit": 4, "degree": 3, "blend_w": 0.65}
            if num_inference_steps == 40
            else {"history_limit": 100, "degree": 4, "blend_w": 0.55}
        )
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=6,
            window_size=2.0,
            flex_window=0.75,
            degree=predictor["degree"],
            ridge_lambda=0.05,
            blend_w=predictor["blend_w"],
            history_limit=predictor["history_limit"],
            coordinate_policy="legacy_fixed_max",
            coordinate_max=50.0,
            tail_actual_steps=3,
            forecast_step_indices=forecast_steps_by_count[num_inference_steps],
        )

    @classmethod
    def for_sd15_continuous_n(cls, num_inference_steps: int = 24) -> "SpectrumCacheConfig":
        """Explicit research candidate for ordinary SD1.5 Euler at positive integer N.

        The discrete factory remains unchanged. The continuous baseline uses
        its six historical anchor masks and coefficients, or midpoint-retimes
        the nearest anchor (ties prefer the lower anchor). Warmup/tail stay real,
        with at most four consecutive forecasts. For N1-80, restore the earliest forecasts
        to real compute, with a count of 10% of N (rounded half up, leaving at least one forecast).
        N14 retains its selected actual anchor at step 8 (zero-based) instead.
        Non-anchor runs retain runtime-normalized predictor coordinates.

        This is mechanical availability, NOT semantic quality qualification for
        novel N or for other schedulers, models, or conditioning routes. The
        StableDiffusionPipeline gate validates the actual Euler grid and the
        exact factory config; invalid requests revert to ordinary UNet compute.
        """
        if type(num_inference_steps) is not int or num_inference_steps < 1:
            raise ValueError("SD1.5 continuous N requires a positive integer.")

        config = cls._for_sd15_continuous_baseline(num_inference_steps)
        if num_inference_steps != 14:
            config = config._with_early_forecast_protection(10)
        return replace(config, sd15_euler_continuous_n_candidate=True)

    @classmethod
    def _for_sd15_continuous_baseline(cls, num_inference_steps: int) -> "SpectrumCacheConfig":
        anchor_counts = (20, 24, 28, 32, 36, 40)
        if num_inference_steps in anchor_counts:
            return cls.for_sd15_variable(num_inference_steps)

        anchor_n = min(anchor_counts, key=lambda anchor: (abs(anchor - num_inference_steps), anchor))
        reference = cls.for_sd15_variable(anchor_n)
        tail = min(3, num_inference_steps)
        eligible = set(
            step for step in _spectrum_retime_qualified_mask(
                reference.forecast_step_indices, anchor_n, num_inference_steps
            )
            if 6 <= step < num_inference_steps - tail
        )
        # N14 retains an actual anchor between the selected forecast groups.
        if num_inference_steps == 14:
            eligible.discard(8)
        # A long retimed run loses prediction anchors; promote actual calls
        # locally without introducing any new forecast steps.
        actual = [step not in eligible for step in range(num_inference_steps)]
        while True:
            runs = []
            start = None
            for index, compute in enumerate(actual + [True]):
                if not compute and start is None:
                    start = index
                elif compute and start is not None:
                    if index - start > 4:
                        runs.append((start, index - 1))
                    start = None
            if not runs:
                break
            for first, last in runs:
                actual[(first + last) // 2] = True

        return replace(
            reference,
            num_inference_steps=num_inference_steps,
            coordinate_policy="runtime_index_normalized",
            tail_actual_steps=tail,
            forecast_step_indices=tuple(step for step, compute in enumerate(actual) if not compute),
        )

    @classmethod
    def for_krea2_raw_variable(cls, num_inference_steps: int = 52) -> "SpectrumCacheConfig":
        """Opt-in Krea 2 Raw paired-CFG integer-N research profile, N1–80.

        N52/P32 and every original N40–60 mask and predictor setting are kept
        unchanged. Outside that window, N<=11 is full real compute; N>=12
        projects the old anchor with real early/tail steps and at most seven
        consecutive forecasts. Only N40/52/60 have previous limited visual
        evidence; other N values are VISUAL_QUALITY_UNREVIEWED.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("Krea 2 Raw variable N requires an integer in [1, 80].")

        anchor_forecast = (
            7, 8, 9, 10, 11, 13, 15, 16, 17, 19, 21, 23, 24, 25, 27, 28,
            29, 30, 31, 32, 33, 35, 37, 39, 40, 41, 42, 43, 44, 45, 47, 49,
        )
        anchor = cls(
            num_inference_steps=52,
            warmup_steps=0,
            window_size=2.0,
            flex_window=0.0,
            forecast_step_indices=anchor_forecast,
            denoiser_call_topology="paired_cfg",
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=100.0,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            predictor_backend="dense",
        )
        if num_inference_steps == 52:
            return anchor
        if num_inference_steps <= 11:
            return replace(
                anchor,
                num_inference_steps=num_inference_steps,
                tail_actual_steps=min(2, num_inference_steps),
                forecast_step_indices=(),
                allow_krea2_raw_variable_n=True,
            )

        anchor_real = tuple(step for step in range(52) if step not in anchor_forecast)
        real = {min(num_inference_steps - 1, round(step * num_inference_steps / 52)) for step in anchor_real}
        real.update(range(7))
        real.update((num_inference_steps - 2, num_inference_steps - 1))
        min_real = math.ceil(num_inference_steps * len(anchor_real) / 52)
        while True:
            ordered = sorted(real)
            gaps = [(right - left - 1, left, right) for left, right in zip(ordered, ordered[1:])]
            longest, left, right = max(gaps, default=(0, 0, 0))
            if longest <= 7 and len(real) >= min_real:
                break
            if longest == 0:
                break
            real.add((left + right) // 2)

        return replace(
            anchor,
            num_inference_steps=num_inference_steps,
            tail_actual_steps=2,
            forecast_step_indices=tuple(step for step in range(num_inference_steps) if step not in real),
            allow_krea2_raw_variable_n=True,
        )

    @classmethod
    def for_kroma_turbo_opd(cls, num_inference_steps: int = 10) -> "SpectrumCacheConfig":
        """Opt-in Kroma v0.3.1 Turbo OPD single-call research profile, N8–12.

        Use the distilled Krea 2 pipeline (fixed mu=1.15) with guidance_scale=0.0
        (conventional CFG 1.0). The five masks preserve at least three initial
        actual steps and the final actual step, with at most two consecutive
        forecasts. Other step counts, weights, and CFG settings are unqualified.
        """
        masks = {
            8: (3, 5, 6),
            9: (3, 5, 7),
            10: (3, 5, 7, 8),
            11: (3, 5, 7, 9),
            12: (4, 6, 8, 9),
        }
        if type(num_inference_steps) is not int or num_inference_steps not in masks:
            raise ValueError("Kroma Turbo OPD requires an integer in [8, 12].")
        forecast = masks[num_inference_steps]
        return cls(
            num_inference_steps=num_inference_steps,
            forecast_step_indices=forecast,
            denoiser_call_topology="single",
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=100.0,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.0,
            history_limit=1,
            predictor_backend="fp32_weighted",
            warmup_steps=0,
            window_size=2.0,
            flex_window=0.0,
            tail_actual_steps=num_inference_steps - 1 - forecast[-1],
        )

    @classmethod
    def for_flux1_dev(cls, num_inference_steps: int = 50) -> "SpectrumCacheConfig":
        """Build the opt-in 50-step FLUX.1-dev distributed-refresh profile.

        The fixed schedule performs 17 full transformer evaluations and 33
        feature forecasts. It was evaluated for FLUX.1-dev text-to-image with
        guidance embeddings; other step counts and conditioning routes are not
        covered by this preset. Cache remains disabled until explicitly enabled.
        """
        if num_inference_steps != 50:
            raise ValueError("for_flux1_dev is supported only at 50 inference steps")

        full_steps = {0, 1, 2, 3, 4, 6, 11, 15, 19, 24, 27, 30, 33, 37, 40, 44, 47}
        return cls(
            num_inference_steps=50,
            warmup_steps=5,
            window_size=2.0,
            flex_window=3.0,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=100,
            predictor_backend="dense",
            coordinate_policy="legacy_fixed_max",
            coordinate_max=50.0,
            tail_actual_steps=0,
            forecast_step_indices=tuple(step for step in range(50) if step not in full_steps),
        )

    @classmethod
    def for_flux1_dev_variable(
        cls, num_inference_steps: int = 50, *, predictor_backend: str = "dense"
    ) -> "SpectrumCacheConfig":
        """Experimental FLUX.1-dev variable-N schedule, isolated from the qualified N50/P33 factory.

        N1–80 is a research input window; N1–11 is full REAL_COMPUTE.
        Outside N40–60, predicted images are VISUAL_QUALITY_UNREVIEWED.
        The N50 dense arm returns the exact historical configuration. Non-anchor steps
        project the historical real-step positions onto i/N, retain its predictor history
        settings, and conservatively cap forecast runs at four steps with a two-step real tail.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("Research FLUX.1-dev variable N requires an integer in [1, 80].")
        if predictor_backend not in {"dense", "fp32_weighted"}:
            raise ValueError("Research FLUX.1-dev variable N permits dense or fp32_weighted only.")

        anchor = cls.for_flux1_dev()
        if num_inference_steps == 50:
            return replace(anchor, predictor_backend=predictor_backend)
        if num_inference_steps <= 11:
            return replace(
                anchor,
                num_inference_steps=num_inference_steps,
                predictor_backend=predictor_backend,
                coordinate_policy="runtime_horizon_normalized",
                tail_actual_steps=min(2, num_inference_steps),
                denoiser_call_topology="single",
                forecast_step_indices=(),
                allow_flux1_variable_n=True,
            )

        original_real = tuple(step for step in range(50) if step not in anchor.forecast_step_indices)
        real = {round(step * num_inference_steps / 50) for step in original_real}
        real.update(range(anchor.warmup_steps))
        real.update(range(num_inference_steps - 2, num_inference_steps))
        min_real = math.ceil(num_inference_steps * len(original_real) / 50)

        # Add real midpoints only where the projected mask is sparse, without
        # guessing a horizon-dependent history length from the old negative studies.
        while True:
            ordered = sorted(real)
            gaps = [(right - left - 1, left, right) for left, right in zip(ordered, ordered[1:])]
            longest, left, right = max(gaps, default=(0, 0, 0))
            if longest <= 4 and len(real) >= min_real:
                break
            if longest == 0:
                break
            real.add((left + right) // 2)

        return replace(
            anchor,
            num_inference_steps=num_inference_steps,
            predictor_backend=predictor_backend,
            coordinate_policy="runtime_horizon_normalized",
            tail_actual_steps=2,
            denoiser_call_topology="single",
            forecast_step_indices=tuple(step for step in range(num_inference_steps) if step not in real),
            allow_flux1_variable_n=True,
        )

    @classmethod
    def for_flux2_klein_base4b(cls, num_inference_steps: int = 50) -> "SpectrumCacheConfig":
        """Build the opt-in 50-step FLUX.2 Klein Base 4B P35 research profile.

        This preset reproduces the owner-reviewed Base 4B 50-step text-to-image
        configuration: 35 forecast steps per CFG lane and 15 full evaluations.
        The non-distilled model guard remains in the FLUX.2 adapter. Other step
        counts, Klein sizes, image-conditioned routes, and product qualification
        are outside this preset's research evidence.

        Cache remains disabled until the caller explicitly enables it.
        """
        if num_inference_steps != 50:
            raise ValueError("for_flux2_klein_base4b is supported only at 50 inference steps")

        return cls(
            num_inference_steps=50,
            warmup_steps=0,
            window_size=2.0,
            flex_window=0.0,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            coordinate_policy="legacy_fixed_max",
            coordinate_max=50.0,
            tail_actual_steps=0,
            forecast_step_indices=(
                6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21,
                22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36,
                37, 38, 39, 40, 42, 43, 44, 45,
            ),
        )

    @classmethod
    def for_flux2_klein_distilled4b_variable(cls, num_inference_steps: int = 4) -> "SpectrumCacheConfig":
        """Build an opt-in experimental FLUX.2 Klein Distilled 4B T2I profile.

        N1–4 and N12 retain full computation. N9–15 (except N12) omit the
        first and last eligible forecast steps. Other N use alternating
        forecasts with growing real-compute margins. The factory does not
        enable caching or qualify other weights, image-conditioned routes,
        or image quality at untested step counts.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("Klein Distilled 4B variable-N research requires integer N in [1, 80]")

        n = num_inference_steps
        steps = ()
        if n > 4 and n != 12:
            start = max(2, (n + 7) // 8)
            tail = max(1, (n + 15) // 16)
            steps = tuple(range(start, n - tail, 2))
            if 9 <= n <= 15:
                steps = steps[1:-1]

        return cls(
            num_inference_steps=n,
            warmup_steps=0,
            window_size=2.0,
            flex_window=0.0,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=4,
            coordinate_policy="runtime_index_normalized",
            coordinate_max=float(n),
            tail_actual_steps=0,
            forecast_step_indices=steps,
        )

    @classmethod
    def for_flux2_klein_base4b_variable(
        cls, num_inference_steps: int = 50, *, predictor_backend: str = "dense"
    ) -> "SpectrumCacheConfig":
        """Build an experimental variable-N Klein Base 4B schedule from its 50-step P35 anchor.

        The original 50-step factory remains unchanged. Other N values keep the
        initial six and final four steps real, project the five interior real
        anchors, and insert real steps into the longest gaps until at least 30%
        of steps are real. Coordinates are runtime-horizon normalized. These are
        research candidates, not GPU/Owner-qualified or distilled presets.
        N1–80 is supported for explicit research opt-in: N1–11 computes every step;
        predictions outside N40–60 are VISUAL_QUALITY_UNREVIEWED.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("Klein Base variable-N research requires integer N in [1, 80]")
        if predictor_backend not in {"dense", "fp32_weighted"}:
            raise ValueError("Klein Base variable-N research supports dense or fp32_weighted")

        anchor = cls.for_flux2_klein_base4b()
        if num_inference_steps == 50:
            return replace(anchor, predictor_backend=predictor_backend)
        if num_inference_steps <= 11:
            return replace(
                anchor,
                num_inference_steps=num_inference_steps,
                predictor_backend=predictor_backend,
                coordinate_policy="runtime_horizon_normalized",
                forecast_step_indices=(),
            )

        # The five interior real anchors are 10, 18, 25, 33, 41 at N=50.
        # Mapping 0..49 onto 0..N-1 has deterministic integer rounding.
        projected_real = set(range(6))
        projected_real.update(range(num_inference_steps - 4, num_inference_steps))
        projected_real.update(
            (step * (num_inference_steps - 1) + 24) // 49 for step in (10, 18, 25, 33, 41)
        )
        target_real_count = max(len(projected_real), math.ceil(num_inference_steps * 0.30))
        while len(projected_real) < target_real_count:
            real_steps = sorted(projected_real)
            left, right = max(
                zip(real_steps, real_steps[1:]), key=lambda pair: (pair[1] - pair[0], -pair[0])
            )
            projected_real.add((left + right) // 2)
        return replace(
            anchor,
            num_inference_steps=num_inference_steps,
            coordinate_policy="runtime_horizon_normalized",
            forecast_step_indices=tuple(
                step for step in range(num_inference_steps) if step not in projected_real
            ),
            predictor_backend=predictor_backend,
        )

    @classmethod
    def for_flux2_klein_base4b_stable_candidate(
        cls, num_inference_steps: int, *, in_domain: bool, history_ok: bool = True, benefit_ok: bool = True
    ) -> "SpectrumCacheConfig":
        """Build an opt-in protection-first Klein Base 4B T2I configuration.

        The caller must confirm the Klein Base 4B model and supported Euler
        request. An empty explicit mask means full computation; callers
        should leave the cache disabled in that case to avoid history overhead.
        This factory does not enable caching or validate image quality.
        """
        from .spectrum_klein_placement import plan

        placement = plan(
            num_inference_steps, in_domain=in_domain, history_ok=history_ok, benefit_ok=benefit_ok
        )
        return cls._for_dense_h1(num_inference_steps, placement.forecast)

    @classmethod
    def for_flux2_klein_base4b_placement_v03(
        cls, sigmas, *, in_domain: bool, history_ok: bool = True, benefit_ok: bool = True
    ) -> "SpectrumCacheConfig":
        """Research opt-in for Klein Base 4B. Pass the shifted Euler grid including zero.

        The caller verifies model and request eligibility. Outside the supported
        step counts or without eligibility, an empty mask means leave caching off.
        """
        from .spectrum_placement import KLEIN_BASE_4B

        return cls._for_flow_placement_v03(sigmas, KLEIN_BASE_4B, in_domain and history_ok and benefit_ok)

    @classmethod
    def _for_flow_placement_v03(cls, sigmas, profile, eligible):
        from .spectrum_placement import forecast_indices

        n = len(sigmas) - 1
        if n < 1:
            raise ValueError("Expected at least one update and a terminal zero")
        eligible = eligible and n in profile.steps
        return cls._for_dense_h1(n, forecast_indices(sigmas, profile) if eligible else ())

    @classmethod
    def _for_dense_h1(cls, num_inference_steps, indices):
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=0,
            window_size=2.0,
            flex_window=0.0,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.0,
            history_limit=1,
            predictor_backend="dense",
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=50.0,
            tail_actual_steps=0,
            forecast_step_indices=indices,
        )

    @classmethod
    def for_flux3_variable(
        cls, num_inference_steps: int, *, checkpoint: str, workflow: str
    ) -> "SpectrumCacheConfig":
        """Build an opt-in FLUX.3 Base/Distilled T2I/I2I research profile.

        The 50-step Base and 16-step Distilled anchors are preserved exactly.
        Integer N1–11 uses full computation; N12–80 uses a bounded forecast mask
        projected from the corresponding anchor. Cache is not enabled by this
        factory. Image quality has not been established for every N and input.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("FLUX.3 variable profile requires integer N in [1, 80]")
        if checkpoint not in ("base", "distilled"):
            raise ValueError("FLUX.3 checkpoint must be 'base' or 'distilled'")
        if workflow not in ("t2i", "i2i"):
            raise ValueError("FLUX.3 workflow must be 't2i' or 'i2i'")

        if checkpoint == "base":
            anchor_n, warmup, degree = 50, 5, 3
            if workflow == "t2i":
                anchor = (
                    6, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 23, 24, 26,
                    27, 29, 30, 32, 33, 35, 36, 38, 39, 41, 42, 44,
                )
                max_run = 2
            else:
                anchor = (8, 12, 18, 24, 30, 36, 42, 44)
                max_run = 1
        else:
            anchor_n, warmup, degree = 16, 4, 2
            anchor = (6, 10)
            max_run = 1

        n = num_inference_steps
        steps = ()
        if n == anchor_n:
            steps = anchor
        elif n > 11:
            # Retain the normalized forecast band, absolute warmup and two final real steps.
            start = max(warmup, ((2 * anchor[0] + 1) * n) // (2 * anchor_n))
            end = min(n - 3, ((2 * anchor[-1] + 1) * n) // (2 * anchor_n))
            span = end - start + 1
            count = min(span, (2 * n * len(anchor) + anchor_n) // (2 * anchor_n))
            while count > 0:
                mask = tuple(start + ((2 * j + 1) * span) // (2 * count) for j in range(count))
                # Sorted distinct indices separated by max_run imply an overlong run.
                if all(mask[i + max_run] - mask[i] != max_run for i in range(len(mask) - max_run)):
                    steps = mask
                    break
                count -= 1

        return cls(
            num_inference_steps=n,
            warmup_steps=min(warmup, n),
            forecast_step_indices=steps,
            degree=degree,
            blend_w=0.35,
            coordinate_policy="runtime_horizon_normalized",
            allow_flux3_image_conditioned=checkpoint == "base" and workflow == "i2i",
            allow_flux3_distilled=checkpoint == "distilled",
            allow_flux3_distilled_image_conditioned=checkpoint == "distilled" and workflow == "i2i",
        )

    @classmethod
    def for_netayume_variable(
        cls, num_inference_steps: int = 50, *, profile: str = "p30", predictor_backend: str = "dense"
    ) -> "SpectrumCacheConfig":
        """Experimental Lumina2 variable-N masks; N50 retains the historical forecast indices.

        This is a research opt-in, not an assertion of semantic quality outside
        the old N50/P6/P9/P30 profiles. The paired CFG lanes stay independent.
        N1–11 is full REAL_COMPUTE; new forecast horizons outside N40–60 are
        VISUAL_QUALITY_UNREVIEWED.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("Neta Yume variable-N research requires integer N in [1, 80]")
        if profile not in {"p6", "p9", "p30"}:
            raise ValueError("Neta Yume variable-N profile must be p6, p9, or p30")
        if predictor_backend not in {"dense", "fp32_weighted"}:
            raise ValueError("Neta Yume variable-N research supports dense or fp32_weighted")
        anchor = _NETAYUME_QUALIFIED_SCHEDULES[{"p6": 0, "p9": 1, "p30": 2}[profile]]
        forecast_steps = _spectrum_retime_qualified_mask(anchor, 50, num_inference_steps)
        if not 40 <= num_inference_steps <= 60:
            forecast_steps = _spectrum_guard_unreviewed_retime(forecast_steps, num_inference_steps, 4)
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=0,
            window_size=3.0,
            flex_window=0.0,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            coordinate_policy="legacy_fixed_max",
            coordinate_max=float(num_inference_steps),
            tail_actual_steps=0,
            forecast_step_indices=forecast_steps,
            denoiser_call_topology="paired_cfg",
            predictor_backend=predictor_backend,
            allow_netayume_variable_n=True,
        )

    @classmethod
    def for_pony_v7_variable(
        cls, num_inference_steps: int = 30, *, profile: str = "p8", predictor_backend: str = "dense"
    ) -> "SpectrumCacheConfig":
        """Experimental AuraFlow variable-N masks; N30 retains the P1/P4/P8 indices.

        The historical 8-unit predictor coordinate horizon scales with N,
        preserving the old N30 anchor convention. N1–11 is all real compute;
        predictions outside N24–40 are VISUAL_QUALITY_UNREVIEWED.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("Pony V7 variable-N research requires integer N in [1, 80]")
        if profile not in {"p1", "p4", "p8"}:
            raise ValueError("Pony V7 variable-N profile must be p1, p4, or p8")
        if predictor_backend not in {"dense", "fp32_weighted"}:
            raise ValueError("Pony V7 variable-N research supports dense or fp32_weighted")
        anchor = _PONY_V7_QUALIFIED_SCHEDULES[{"p1": 0, "p4": 1, "p8": 2}[profile]]
        forecast_steps = _spectrum_retime_qualified_mask(anchor, 30, num_inference_steps)
        if not 24 <= num_inference_steps <= 40:
            forecast_steps = _spectrum_guard_unreviewed_retime(forecast_steps, num_inference_steps, 2)
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=0,
            window_size=3.0,
            flex_window=0.0,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.25,
            history_limit=8,
            coordinate_policy="legacy_fixed_max",
            coordinate_max=8.0 * num_inference_steps / 30,
            tail_actual_steps=0,
            forecast_step_indices=forecast_steps,
            denoiser_call_topology="single",
            predictor_backend=predictor_backend,
            allow_pony_v7_variable_n=True,
        )

    @classmethod
    def for_anima_base_placement_v03(
        cls, sigmas, *, in_domain: bool, history_ok: bool = True, benefit_ok: bool = True
    ) -> "SpectrumCacheConfig":
        """Experimental Anima Base T2I profile for 64 or 79 steps.

        Pass the full shifted FlowMatch Euler grid including zero. The caller
        confirms Base (not Turbo), standard shift 3, 512 square, CFG 4 and the
        same grid for the request. Leave caching disabled for an empty mask.
        """
        from .spectrum_placement import ANIMA_BASE

        return cls._for_flow_placement_v03(sigmas, ANIMA_BASE, in_domain and history_ok and benefit_ok)

    @classmethod
    def for_anima_variable(cls, num_inference_steps: int = 30) -> "SpectrumCacheConfig":
        """Build the opt-in ordinary Anima variable-step profile.

        The profile uses ``runtime_horizon_normalized`` coordinates (`2*i/N - 1`) and the
        qualified ordinary-Anima predictor coefficients. The historical 30-step schedule
        remains the identity anchor. At 20 and 30 steps the existing ``warmup=8 / tail=5``
        protection floors are preserved. Above 30 steps, warmup and tail are scaled from
        the 30-step geometry to avoid increasing forecast pressure simply because the run
        is longer.

        Qualification covers the pinned ordinary Anima Base v1.0 route at 20/30/40 steps.
        Few-step/Turbo routes remain separate and this factory intentionally rejects
        values below 20.
        """
        if num_inference_steps < 20:
            raise ValueError("for_anima_variable requires num_inference_steps >= 20; few-step/Turbo routes are separate")

        warmup_steps = max(8, math.ceil(8 * num_inference_steps / 30))
        tail_actual_steps = max(5, math.ceil(5 * num_inference_steps / 30))
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=warmup_steps,
            window_size=2.0,
            flex_window=0.25,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=100,
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=50.0,
            tail_actual_steps=tail_actual_steps,
        )

    @classmethod
    def for_anima_base_turbo_variable(
        cls, num_inference_steps: int = 30, *, checkpoint: str
    ) -> "SpectrumCacheConfig":
        """Experimental Anima text-to-image Base/Turbo integer-N1–80 profile.

        Select the checkpoint explicitly; Base and Turbo have different low-step
        schedules. Base N1–8 and Turbo N1–5 perform full computation. The ordinary
        Anima factory is unchanged. Calling this factory does not enable caching.
        Image quality is not established for every step count or input.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("Anima Base/Turbo variable profile requires integer N in [1, 80]")
        if checkpoint not in ("base", "turbo"):
            raise ValueError("Anima checkpoint must be 'base' or 'turbo'")
        n = num_inference_steps
        config = replace(cls.for_anima_variable(max(20, n)), history_limit=6)
        if n >= 30 and checkpoint == "base":
            return config
        if n >= 20:
            warmup = max(5, math.ceil(5 * n / 19))
            tail = max(2, math.ceil(2 * n / 19))
            cap = 1 if checkpoint == "base" else 2
            steps = tuple(i for i in range(warmup, n - tail) if (i - warmup) % (cap + 1) < cap)
            return replace(config, warmup_steps=warmup, tail_actual_steps=tail, forecast_step_indices=steps)

        # The low-step masks are calibrated separately rather than retimed.
        masks = {
            "base": {
                9: (6,),
                10: (6,),
                11: (7,),
                12: (5, 7, 9),
                13: (5, 7, 8, 10),
                14: (5, 7, 9, 11),
                15: (5, 8, 10, 12),
                16: (5, 7, 9, 11, 13),
                17: (5, 7, 9, 11, 14),
                18: (5, 7, 9, 11, 13, 15),
                19: (5, 8, 10, 12, 14, 16),
            },
            "turbo": {
                6: (3,),
                7: (3, 4),
                8: (3, 5),
                9: (4, 6),
                10: (5, 7),
                11: (5, 7),
                12: (5, 7, 9),
                13: (5, 8, 10),
                14: (5, 7, 9, 11),
                15: (5, 6, 8, 9, 11, 12),
                16: (5, 7, 9, 11, 13),
                17: (5, 6, 7, 9, 10, 11, 13, 14),
                18: (5, 6, 7, 9, 10, 11, 13, 14, 15),
                19: (5, 7, 8, 10, 11, 12, 14, 15, 16),
            },
        }
        steps = masks[checkpoint].get(n, ())
        if not steps:
            return replace(config, num_inference_steps=n, warmup_steps=n, tail_actual_steps=0, forecast_step_indices=())
        short_history = checkpoint == "turbo" and n <= 9
        return replace(
            config,
            num_inference_steps=n,
            warmup_steps=3 if short_history else 5,
            tail_actual_steps=2,
            degree=2 if short_history else 4,
            history_limit=3 if short_history else 6,
            forecast_step_indices=steps,
        )

    @classmethod
    def for_wan21_13b_variable(cls, num_inference_steps: int = 50) -> "SpectrumCacheConfig":
        """Research reentry profile for text-only Wan2.1 T2V 1.3B.

        The historical N40–60 schedule is unchanged (including N50 mid19/keep10).
        New integer N20–39/61–80 projects the same early/tail and 2-of-3 mask;
        N1–19 executes every step. New-N video quality is VISUAL_QUALITY_UNREVIEWED.
        This does not qualify Wan2.1 14B, Wan2.2, I2V or production video.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("for_wan21_13b_variable requires integer N in [1, 80]")
        early = max(1, math.floor(0.22 * num_inference_steps + 0.5))
        tail = max(1, math.floor(0.20 * num_inference_steps + 0.5))
        forecast = (
            tuple(index for index in range(early, num_inference_steps - tail) if (index - early) % 3 != 1)
            if num_inference_steps >= 20 else ()
        )
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=early,
            window_size=2.0,
            flex_window=0.0,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=100,
            predictor_backend="dense",
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=50.0,
            tail_actual_steps=tail,
            forecast_step_indices=forecast,
        )

    @classmethod
    def for_wan21_13b_nfe12_nested(cls) -> "SpectrumCacheConfig":
        """Opt-in Wan2.1 T2V 1.3B 50-step / NFE12 research-adopted profile.

        The exact sparse layout was visually acceptable in two V20 holdouts;
        this does not qualify other Wan variants or production video quality.
        """
        actual_steps = (0, 1, 2, 3, 7, 11, 18, 26, 34, 38, 42, 49)
        return replace(
            cls.for_wan21_13b_variable(50),
            warmup_steps=4,
            tail_actual_steps=1,
            forecast_step_indices=tuple(i for i in range(50) if i not in actual_steps),
        )

    @classmethod
    def for_wan21_13b_nfe12_anchored_variable(cls, num_inference_steps: int = 50) -> "SpectrumCacheConfig":
        """Opt-in Wan2.1 text-only T2V 1.3B integer N1–80 NFE12-anchor research.

        Historical N40–60 schedules are identical, notably the N50/NFE12 mask
        and Owner-preferred N60 EARLY_15. N1–19 is full REAL_COMPUTE. Other
        N20–39/61–80 retime N50 real anchors, use at least 25% real calls,
        and cap forecast runs at four steps. Those N are
        VISUAL_QUALITY_UNREVIEWED, not accepted video quality.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("Wan NFE12 anchored variable profile requires integer N in [1, 80]")
        if num_inference_steps == 50:
            return cls.for_wan21_13b_nfe12_nested()

        n = num_inference_steps
        if n <= 19:
            return replace(
                cls.for_wan21_13b_nfe12_nested(),
                num_inference_steps=n,
                warmup_steps=min(4, n),
                tail_actual_steps=1,
                forecast_step_indices=(),
            )
        if n == 60:
            real = (0, 1, 2, 3, 5, 7, 10, 14, 19, 25, 32, 39, 46, 52, 59)
        else:
            anchor = (0, 1, 2, 3, 7, 11, 18, 26, 34, 38, 42, 49)
            real = {0, 1, 2, 3, n - 1}
            for old_step in anchor[4:-1]:
                mapped = (2 * old_step + 1) * n // 100
                real.add(max(4, min(n - 2, mapped)))
            minimum = max(len(anchor), math.ceil(n / 4))
            while len(real) < minimum:
                gaps = [(right - left, left, right) for left, right in zip(sorted(real), sorted(real)[1:])]
                width, left, right = max(gaps, key=lambda gap: (gap[0], -gap[1]))
                real.add((left + right) // 2)
            if not 40 <= n <= 60:
                # Temporal conservatism for unreviewed horizons only: no run of
                # more than four skipped transformer-body evaluations.
                while True:
                    gaps = [(right - left, left, right) for left, right in zip(sorted(real), sorted(real)[1:])]
                    width, left, right = max(gaps, key=lambda gap: (gap[0], -gap[1]))
                    if width <= 5:
                        break
                    real.add((left + right) // 2)
            real = tuple(sorted(real))

        real_set = frozenset(real)
        return replace(
            cls.for_wan21_13b_nfe12_nested(),
            num_inference_steps=n,
            warmup_steps=4,
            tail_actual_steps=1,
            forecast_step_indices=tuple(i for i in range(n) if i not in real_set),
        )

    @classmethod
    def for_wan21_13b_nfe11_add5(cls) -> "SpectrumCacheConfig":
        """Opt-in Wan2.1 T2V 1.3B 50-step / NFE11 challenge profile.

        The exact sparse layout was marginally visually acceptable in the
        V20 holdouts; it is a research challenger, not the preferred profile.
        """
        actual_steps = (0, 1, 2, 3, 5, 11, 18, 26, 34, 42, 49)
        return replace(
            cls.for_wan21_13b_variable(50),
            warmup_steps=4,
            tail_actual_steps=1,
            forecast_step_indices=tuple(i for i in range(50) if i not in actual_steps),
        )

    @classmethod
    def for_qwen_image_variable(cls, num_inference_steps: int = 20) -> "SpectrumCacheConfig":
        """Construct a bounded Qwen-Image variable-step cache profile.

        Supports Qwen-Image-2512 text-to-image and single-reference
        Qwen-Image-Edit-2511 with positive integer N1–80. Historical N16–40
        configs are unchanged; new-N forecasts are VISUAL_QUALITY_UNREVIEWED.
        N1–11 is full REAL_COMPUTE. Calling the factory does not enable cache.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("for_qwen_image_variable requires integer N in [1, 80]")

        warmup_steps = max(1, math.floor(0.30 * num_inference_steps + 0.5))
        tail_actual_steps = max(1, math.floor(0.20 * num_inference_steps + 0.5))
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=warmup_steps,
            window_size=2.0,
            flex_window=0.25,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=20.0,
            tail_actual_steps=tail_actual_steps,
            forecast_step_indices=() if num_inference_steps <= 11 else None,
            max_consecutive_forecast_steps=(
                3 if num_inference_steps >= 12 and not 16 <= num_inference_steps <= 40 else None
            ),
        )

    @classmethod
    def for_zimage_turbo(cls) -> "SpectrumCacheConfig":
        """Opt-in Z-Image Turbo research profile: P3_356, 8 forwards, 3 forecasts.

        Qualified only for the owner's narrow NF4/BF16 0.42.1 visual probe;
        P4 remains challenge-only. This is not a default cache setting.
        """
        return cls(
            num_inference_steps=8,
            warmup_steps=3,
            window_size=2.0,
            flex_window=0.0,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            predictor_backend="dense",
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=8.0,
            tail_actual_steps=1,
            forecast_step_indices=(3, 5, 6),
        )

    @classmethod
    def for_zimage_turbo_variable(cls, num_inference_steps: int = 8) -> "SpectrumCacheConfig":
        """Opt-in N1–80 Turbo research profile; preserve the N8 P3_356 anchor.

        Only the tested NF4 T2I scenes have narrow Owner visual acceptance.
        Unmeasured N values are VISUAL_QUALITY_UNREVIEWED, not production defaults.
        """
        n = num_inference_steps
        if type(n) is not int or not 1 <= n <= 80:
            raise ValueError("for_zimage_turbo_variable requires integer N in [1, 80]")
        anchor = cls.for_zimage_turbo()
        if n == 8:
            return anchor
        warm = min(n, max(3, (3 * n + 4) // 8))
        tail = max(1, (n + 4) // 8)
        # Repeat the anchor's forecast/real/forecast pattern inside protected margins.
        mask = () if n <= 5 else tuple(i for i in range(warm, n - tail) if (i - warm) % 3 != 1)
        return replace(
            anchor, num_inference_steps=n, warmup_steps=warm, tail_actual_steps=tail, forecast_step_indices=mask
        )

    @classmethod
    def for_zimage_base_late50(cls, num_inference_steps: int = 28) -> "SpectrumCacheConfig":
        """Opt-in N1–80 Base LATE50 research profile; keep legacy factories unchanged.

        Retain the last half of the V01 nonconsecutive forecast mask (N28 uses
        P8_SPREAD), rounded down with at least one forecast when nonempty.
        N1–11 is full compute. Only the V04 bicycle scenes were visually reviewed
        for LATE50; other inputs/N are VISUAL_QUALITY_UNREVIEWED. LATE75 remains
        a research challenge, not an adopted profile. Cache is not enabled here.
        """
        cfg = cls.for_zimage_base_variable(
            num_inference_steps, profile="p8_spread" if num_inference_steps == 28 else "p12"
        )
        mask = cfg.forecast_step_indices
        k = max(1, len(mask) // 2) if mask else 0
        return replace(cfg, forecast_step_indices=mask[-k:] if k else ())

    @classmethod
    def for_zimage_base_variable(
        cls, num_inference_steps: int = 28, *, profile: str = "p12"
    ) -> "SpectrumCacheConfig":
        """Opt-in Z-Image Base research profiles; the historical P12 remains the default.

        28-step P12 was visually selected in the owner's narrow NF4 0.42.1 probe.
        N28/P8_SPREAD is a separately selected, narrowly owner-reviewed research
        alternative; the two original scenes do not establish general quality.
        N20–40 keeps the historical, not requalified schedule. Other integer
        N1–80 values are opt-in CPU research candidates and VISUAL_QUALITY_UNREVIEWED.
        N1–11 computes every step; P8_SPREAD remains restricted to N28.
        P13_355 remains challenge-only; cache is never enabled by default.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("for_zimage_base_variable requires integer N in [1, 80]")
        if profile not in ("p12", "p8_spread"):
            raise ValueError("Z-Image Base variable-N profile must be 'p12' or 'p8_spread'")
        if profile == "p8_spread" and num_inference_steps != 28:
            raise ValueError("Z-Image Base p8_spread is research-qualified only at N28")

        early_actual_steps = max(1, math.floor(9 * num_inference_steps / 28 + 0.5))
        tail_actual_steps = max(1, math.floor(4 * num_inference_steps / 28 + 0.5))
        if num_inference_steps == 28:
            forecast_steps = (
                (9, 11, 13, 15, 17, 19, 21, 23)
                if profile == "p8_spread"
                else (9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23)
            )
        elif num_inference_steps <= 11:
            forecast_steps = ()
        else:
            forecast_steps = tuple(range(early_actual_steps, num_inference_steps - tail_actual_steps, 2))
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=early_actual_steps,
            window_size=2.0,
            flex_window=0.0,
            degree=3,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=28,
            predictor_backend="dense",
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=28.0,
            tail_actual_steps=tail_actual_steps,
            forecast_step_indices=forecast_steps,
        )

    @classmethod
    def _for_sd35_p13(cls) -> "SpectrumCacheConfig":
        # Output-cut, 28-step profile. Prediction placement is part of the profile.
        return cls(
            num_inference_steps=28,
            warmup_steps=5,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            predictor_backend="chunked",
            coordinate_policy="runtime_index_normalized",
            tail_actual_steps=2,
            forecast_step_indices=(5, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24),
        )

    @classmethod
    def _for_sd35_variable_n(cls, num_inference_steps: int) -> "SpectrumCacheConfig":
        """Research-only N28/P13 midpoint retiming, with no more than two adjacent forecasts.

        The original 28-step anchor is reproduced exactly. Every other N needs
        native CPU and real-weight owner review before any limited Source decision.
        """
        if type(num_inference_steps) is not int or not 20 <= num_inference_steps <= 40:
            raise ValueError("SD3.5 variable-N research requires integer N in [20, 40]")

        n = num_inference_steps
        warmup = max(4, math.ceil(5 * n / 28))
        tail = max(2, math.ceil(2 * n / 28))
        anchor = (5, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24)
        retimed = _spectrum_retime_qualified_mask(anchor, 28, n)
        steps = []
        for step in retimed:
            if step < warmup or step >= n - tail:
                continue
            # Prevent resampling from creating a longer forecast run than P13's
            # two-step runs. The original N28 mask is not modified.
            if len(steps) >= 2 and steps[-2:] == [step - 2, step - 1]:
                continue
            steps.append(step)

        return cls(
            num_inference_steps=n,
            warmup_steps=warmup,
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            predictor_backend="chunked",
            coordinate_policy="runtime_index_normalized",
            tail_actual_steps=tail,
            forecast_step_indices=tuple(steps),
            allow_sd35_variable_n=True,
        )

    @classmethod
    def for_sd35_large_variable(cls, num_inference_steps: int = 28) -> "SpectrumCacheConfig":
        """STAGED variable-N candidate for SD3.5 Large, explicitly opt-in only."""
        return cls._for_sd35_variable_n(num_inference_steps)

    @classmethod
    def for_sd35_medium_variable(cls, num_inference_steps: int = 28) -> "SpectrumCacheConfig":
        """STAGED variable-N candidate for SD3.5 Medium, explicitly opt-in only."""
        return cls._for_sd35_variable_n(num_inference_steps)

    @classmethod
    def _for_sd35_large_relayout_n(cls, num_inference_steps: int) -> "SpectrumCacheConfig":
        """Research-only Large relayout at integer N1–80.

        N20/24/28/32/40/48 are byte-identical to the Owner-reviewed profiles.
        Unreviewed N20–80 projects the same sparse relayout rule; N1–19 is all
        real compute to retain low-N HOLD. Other N / weights / conditions are not
        image-quality qualified. The historical P13/variable-N route is separate.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("SD3.5 Large relayout requires integer N in [1, 80]")
        n = num_inference_steps
        if 20 <= n <= 40:
            base = cls._for_sd35_variable_n(n)
        else:
            warmup = min(n, max(4, math.ceil(5 * n / 28)))
            tail = min(n, max(2, math.ceil(2 * n / 28)))
            base = cls(
                num_inference_steps=n,
                warmup_steps=warmup,
                degree=2,
                ridge_lambda=0.1,
                blend_w=0.5,
                history_limit=8,
                predictor_backend="chunked",
                coordinate_policy="runtime_index_normalized",
                tail_actual_steps=tail,
                forecast_step_indices=(),
                allow_sd35_variable_n=True,
            )

        first = max(6, (5 * n + 27) // 28)
        last = n - base.tail_actual_steps
        candidates = tuple(range(first, last, 2)) if n >= 20 else ()
        quota = min(len(candidates), n // 3)

        def spread(values: tuple[int, ...], count: int) -> tuple[int, ...]:
            if count <= 0:
                return ()
            if count >= len(values):
                return values
            if count == 1:
                return (values[len(values) // 2],)
            return tuple(
                values[(j * (len(values) - 1) + (count - 1) // 2) // (count - 1)]
                for j in range(count)
            )

        sparse = spread(candidates, quota)
        shifted = tuple(range(first + 1, last, 2))
        indices = spread(shifted, len(sparse)) if len(shifted) >= len(sparse) else sparse
        return replace(base, forecast_step_indices=indices, allow_sd35_large_relayout_n=True)

    @classmethod
    def for_sd35_large_relayout(cls, num_inference_steps: int = 28) -> "SpectrumCacheConfig":
        """Opt-in Large integer-N1–80; only six original masks have Owner review."""
        return cls._for_sd35_large_relayout_n(num_inference_steps)

    @classmethod
    def _for_sd35_medium_continuous_n(cls, num_inference_steps: int) -> "SpectrumCacheConfig":
        """Opt-in Medium positive-integer N with bounded experimental masks.

        N12/16 SPARSE, N28 baseline and N48 exploratory stay byte-identical.
        Other N12–80 project the sparse every-other-step rule, with real warmup
        and tail; N1–11 and N81+ compute every step. Experimental N images are
        VISUAL_QUALITY_UNREVIEWED and the cache remains off by default.
        """
        if type(num_inference_steps) is not int or num_inference_steps < 1:
            raise ValueError("SD3.5 Medium continuous-N requires positive integer N")
        n = num_inference_steps
        if n == 28:
            return replace(cls._for_sd35_variable_n(n), allow_sd35_medium_continuous_n=True)
        reviewed_forecast = {
            12: (6, 8),
            16: (6, 8, 10, 12),
            48: (9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43),
        }
        tail = min(n, max(2, (2 * n + 27) // 28))
        indices = reviewed_forecast.get(n)
        if indices is None:
            first = max(6, (5 * n + 27) // 28)
            indices = tuple(range(first, n - tail, 2)) if 12 <= n <= 80 else ()
        return cls(
            num_inference_steps=n,
            warmup_steps=min(n, max(4, (5 * n + 27) // 28)),
            degree=2,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            predictor_backend="chunked",
            coordinate_policy="runtime_index_normalized",
            tail_actual_steps=tail,
            forecast_step_indices=indices,
            allow_sd35_variable_n=True,
            allow_sd35_medium_continuous_n=True,
        )

    @classmethod
    def for_sd35_medium_continuous_n(cls, num_inference_steps: int = 28) -> "SpectrumCacheConfig":
        """Medium integer-N opt-in; N81+ is accepted but all real compute."""
        return cls._for_sd35_medium_continuous_n(num_inference_steps)

    @classmethod
    def for_sd35_large(cls) -> "SpectrumCacheConfig":
        """Experimental SD3.5 Large 28-step output prediction, P13.

        Explicit opt-in only. P14 is not part of this research profile.
        """
        return cls._for_sd35_p13()

    @classmethod
    def for_sd35_medium(cls) -> "SpectrumCacheConfig":
        """Experimental SD3.5 Medium 28-step output prediction, P13.

        Explicit opt-in only. Evaluation is limited to the observed settings.
        """
        return cls._for_sd35_p13()

    @classmethod
    def for_qwen_image21_variable(
        cls, num_inference_steps: int = 20, *, forecast_fraction: float = 0.55
    ) -> "SpectrumCacheConfig":
        """Opt-in Qwen-Image 2.1 native-KV profile for positive integer N1–80.

        N16–40 preserves the historical 55% default and alternate fractions.
        Outside that window, only the exact 55% factory config is enable-eligible;
        new N is VISUAL_QUALITY_UNREVIEWED, not owner quality-approved.
        N1–11 computes every step; native-KV first-step prefill stays real.
        """
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 80:
            raise ValueError("for_qwen_image21_variable requires integer N in [1, 80]")
        if not 0.0 < forecast_fraction < 1.0:
            raise ValueError("forecast_fraction must be between 0 and 1")
        warmup_steps = min(num_inference_steps, max(5, round(0.18 * num_inference_steps)))
        tail_actual_steps = min(num_inference_steps, max(2, round(0.08 * num_inference_steps)))
        eligible = list(range(warmup_steps, max(warmup_steps, num_inference_steps - tail_actual_steps)))
        desired = min(len(eligible), round(forecast_fraction * num_inference_steps))
        anchors = len(eligible) - desired
        real_positions = {
            eligible[max(0, min(((j + 1) * (len(eligible) + 1)) // (anchors + 1) - 1, len(eligible) - 1))]
            for j in range(anchors)
        }
        forecast_steps = tuple(step for step in eligible if step not in real_positions)
        if num_inference_steps <= 11:
            forecast_steps = ()
        elif not 16 <= num_inference_steps <= 40:
            # Limit unreviewed native-KV target-only prediction bursts.
            forecast_steps = _spectrum_guard_unreviewed_retime(forecast_steps, num_inference_steps, 3)
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=warmup_steps,
            window_size=2.0,
            flex_window=0.25,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.5,
            history_limit=8,
            predictor_backend="bounded",
            predictor_cache_bytes=32 * 1024 * 1024,
            predictor_chunk_size=131_072,
            coordinate_policy="runtime_horizon_normalized",
            coordinate_max=20.0,
            tail_actual_steps=tail_actual_steps,
            forecast_step_indices=forecast_steps,
        )

    @classmethod
    def for_moss_image_variable(cls, num_inference_steps: int = 50) -> "SpectrumCacheConfig":
        """Opt-in variable-step MOSS H1 + FP32 weighted predictor.

        N50 uses the reference F28 schedule. Other N share the deterministic
        schedule formula; N<18 is not eligible for this cache preset.
        Calling this factory alone does not enable the cache.
        """
        from .spectrum_moss_variable_n import moss_variable_n_forecast_indices

        steps = moss_variable_n_forecast_indices(num_inference_steps)
        if not steps:
            raise ValueError("MOSS variable-step cache requires N>=18; keep cache OFF at lower N")
        return cls(
            num_inference_steps=num_inference_steps,
            warmup_steps=8,
            window_size=2.0,
            flex_window=0.25,
            degree=4,
            ridge_lambda=0.1,
            blend_w=0.55,
            history_limit=6,
            predictor_backend="fp32_weighted",
            coordinate_policy="runtime_index_normalized",
            tail_actual_steps=2,
            forecast_step_indices=steps,
        )

    def __post_init__(self) -> None:
        if self.num_inference_steps < 1:
            raise ValueError("num_inference_steps must be >= 1")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.flex_window < 0:
            raise ValueError("flex_window must be >= 0")
        if self.degree < 0:
            raise ValueError("degree must be >= 0")
        if self.ridge_lambda < 0:
            raise ValueError("ridge_lambda must be >= 0")
        if not 0.0 <= self.blend_w <= 1.0:
            raise ValueError("blend_w must be in [0, 1]")
        if self.history_limit < 1:
            raise ValueError("history_limit must be >= 1")
        if self.predictor_backend not in {"dense", "chunked", "bounded", "fp32_weighted"}:
            raise ValueError('predictor_backend must be "dense", "chunked", "bounded", or "fp32_weighted"')
        if self.predictor_cache_bytes < 0:
            raise ValueError("predictor_cache_bytes must be >= 0")
        if self.predictor_chunk_size < 1:
            raise ValueError("predictor_chunk_size must be >= 1")
        if self.coordinate_policy not in {
            "legacy_fixed_max",
            "runtime_index_normalized",
            "runtime_horizon_normalized",
        }:
            raise ValueError(
                'coordinate_policy must be "legacy_fixed_max", "runtime_index_normalized", '
                'or "runtime_horizon_normalized"'
            )
        if self.coordinate_max <= 0:
            raise ValueError("coordinate_max must be > 0")
        if self.tail_actual_steps < 0:
            raise ValueError("tail_actual_steps must be >= 0")
        if self.tail_actual_steps > self.num_inference_steps:
            raise ValueError("tail_actual_steps must be <= num_inference_steps")
        if self.max_consecutive_forecast_steps is not None:
            if (
                isinstance(self.max_consecutive_forecast_steps, bool)
                or not isinstance(self.max_consecutive_forecast_steps, int)
                or self.max_consecutive_forecast_steps < 1
            ):
                raise ValueError("max_consecutive_forecast_steps must be an integer >= 1 when provided")
            if self.forecast_step_indices is not None:
                raise ValueError(
                    "max_consecutive_forecast_steps cannot be combined with forecast_step_indices"
                )
        if self.denoiser_call_topology not in {"auto", "single", "paired_cfg"}:
            raise ValueError('denoiser_call_topology must be "auto", "single", or "paired_cfg"')
        if self.forecast_step_indices is not None:
            indices = tuple(int(step) for step in self.forecast_step_indices)
            if len(set(indices)) != len(indices):
                raise ValueError("forecast_step_indices must not contain duplicate step indices")
            if any(step < 0 or step >= self.num_inference_steps for step in indices):
                raise ValueError("forecast_step_indices must be within the configured denoising-step range")
            indices = tuple(sorted(indices))
            if self.tail_actual_steps and any(
                step >= self.num_inference_steps - self.tail_actual_steps for step in indices
            ):
                raise ValueError("forecast_step_indices cannot overlap tail_actual_steps")
            self.forecast_step_indices = indices
        if self.cosmos_runtime_state_callback is not None and not callable(self.cosmos_runtime_state_callback):
            raise ValueError("cosmos_runtime_state_callback must be callable when provided")


@dataclass
class _EulerPlacementV03Config(SpectrumCacheConfig):
    """Preserve the SD opt-in across dataclass replacement without changing legacy profiles."""

    euler_placement_v03: bool = True


class SpectrumSchedule:
    """Adaptive SPECTRUM refresh schedule using denoising-loop step indices."""

    def __init__(self, config: SpectrumCacheConfig):
        self.config = config
        self._explicit_forecast_steps = (
            frozenset(config.forecast_step_indices) if config.forecast_step_indices is not None else None
        )
        self._guarded_forecast_steps = (
            self._compile_guarded_forecast_steps()
            if self._explicit_forecast_steps is None and config.max_consecutive_forecast_steps is not None
            else None
        )
        self.reset()

    def reset(self) -> None:
        self.cached_run_length = 0
        self.current_window = float(self.config.window_size)

    def _compile_guarded_forecast_steps(self) -> frozenset[int]:
        base_config = replace(self.config, max_consecutive_forecast_steps=None)
        base_schedule = SpectrumSchedule(base_config)
        compute_mask = [base_schedule.decide(step) for step in range(self.config.num_inference_steps)]
        max_run = int(self.config.max_consecutive_forecast_steps)

        while True:
            start = None
            overlong = None
            for step, should_compute in enumerate(compute_mask):
                if not should_compute and start is None:
                    start = step
                if should_compute and start is not None:
                    if step - start > max_run:
                        overlong = (start, step - 1)
                        break
                    start = None
            if overlong is None and start is not None:
                if len(compute_mask) - start > max_run:
                    overlong = (start, len(compute_mask) - 1)

            if overlong is None:
                break

            first, last = overlong
            compute_mask[(first + last) // 2] = True

        return frozenset(step for step, should_compute in enumerate(compute_mask) if not should_compute)

    def decide(self, step_index: int) -> bool:
        if self.config.tail_actual_steps and step_index >= self.config.num_inference_steps - self.config.tail_actual_steps:
            self.cached_run_length = 0
            return True

        if self._explicit_forecast_steps is not None:
            return step_index not in self._explicit_forecast_steps
        if self._guarded_forecast_steps is not None:
            return step_index not in self._guarded_forecast_steps

        should_compute = True
        if step_index >= self.config.warmup_steps:
            width = max(1, math.floor(self.current_window))
            should_compute = ((self.cached_run_length + 1) % width) == 0
            if should_compute:
                self.current_window = round(self.current_window + self.config.flex_window, 3)

        if should_compute:
            self.cached_run_length = 0
        else:
            self.cached_run_length += 1
        return should_compute


class SpectrumForecaster:
    """Chebyshev ridge predictor with a local first-order blend."""

    _CHUNKED_COEFFICIENT_SIZE = 262_144

    def __init__(self, config: SpectrumCacheConfig):
        self.config = config
        self.steps: list[int] = []
        self.features: list[torch.Tensor] = []
        self._coef: torch.Tensor | None = None
        self._history_design: torch.Tensor | None = None
        self._history_chol: torch.Tensor | None = None
        self._coef_slab: torch.Tensor | None = None
        self._slab_elements = 0
        self._shape: torch.Size | None = None

    def reset(self) -> None:
        self.steps.clear()
        self.features.clear()
        self._coef = None
        self._history_design = None
        self._history_chol = None
        self._coef_slab = None
        self._slab_elements = 0
        self._shape = None

    def update(self, step: int, feature: torch.Tensor) -> None:
        feature = feature.detach().clone()
        if self._shape is None:
            self._shape = feature.shape
        elif feature.shape != self._shape:
            raise ValueError(f"SPECTRUM feature shape changed: {self._shape} -> {feature.shape}")

        self.steps.append(int(step))
        self.features.append(feature)
        self.steps = self.steps[-self.config.history_limit :]
        self.features = self.features[-self.config.history_limit :]
        self._coef = None
        self._history_design = None
        self._history_chol = None
        self._coef_slab = None
        self._slab_elements = 0

    def history_bytes(self) -> int:
        return sum(feature.numel() * feature.element_size() for feature in self.features)

    def predictor_state_bytes(self) -> int:
        tensors = (self._coef, self._history_design, self._history_chol, self._coef_slab)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors if tensor is not None)

    def _tau(self, steps: torch.Tensor) -> torch.Tensor:
        if self.config.coordinate_policy == "legacy_fixed_max":
            return (steps - self.config.coordinate_max / 2.0) * (2.0 / self.config.coordinate_max)
        if self.config.coordinate_policy == "runtime_index_normalized":
            if self.config.num_inference_steps == 1:
                return torch.zeros_like(steps)
            return 2.0 * steps / float(self.config.num_inference_steps - 1) - 1.0
        if self.config.coordinate_policy == "runtime_horizon_normalized":
            return 2.0 * steps / float(self.config.num_inference_steps) - 1.0
        raise RuntimeError(f"Unsupported SPECTRUM coordinate policy: {self.config.coordinate_policy}")

    def _design(self, tau: torch.Tensor) -> torch.Tensor:
        tau = tau.reshape(-1, 1)
        columns = [torch.ones_like(tau)]
        if self.config.degree >= 1:
            columns.append(tau)
        for _ in range(2, self.config.degree + 1):
            columns.append(2 * tau * columns[-1] - columns[-2])
        return torch.cat(columns[: self.config.degree + 1], dim=1)

    def _ridge_cholesky(self, design: torch.Tensor) -> torch.Tensor:
        order = design.shape[1]
        design_t = design.transpose(0, 1)
        gram = design_t @ design
        identity = torch.eye(order, device=design.device, dtype=torch.float32)
        gram = gram + self.config.ridge_lambda * identity
        try:
            return torch.linalg.cholesky(gram)
        except RuntimeError:
            jitter = 1e-6 * gram.diag().mean().clamp_min(1e-12)
            return torch.linalg.cholesky(gram + jitter * identity)

    @torch.compiler.disable
    def _fit_dense(self) -> None:
        if self._coef is not None:
            return
        if not self.features:
            raise ValueError("SPECTRUM cannot predict before a full-compute feature has been recorded.")

        device = self.features[-1].device
        steps = torch.tensor(self.steps, device=device, dtype=torch.float32)
        design = self._design(self._tau(steps)).to(torch.float32)
        features = torch.stack([feature.reshape(-1) for feature in self.features], dim=0).to(torch.float32)
        design_t = design.transpose(0, 1)
        chol = self._ridge_cholesky(design)
        self._coef = torch.cholesky_solve(design_t @ features, chol).to(self.features[-1].dtype)

    @torch.compiler.disable
    def _fit_history_solver(self) -> None:
        if self._history_design is not None and self._history_chol is not None:
            return
        if not self.features:
            raise ValueError("SPECTRUM cannot predict before a full-compute feature has been recorded.")

        device = self.features[-1].device
        steps = torch.tensor(self.steps, device=device, dtype=torch.float32)
        design = self._design(self._tau(steps)).to(torch.float32)
        self._history_design = design
        self._history_chol = self._ridge_cholesky(design)

    def _local_first_order(self, step: int) -> torch.Tensor:
        if len(self.features) < 2:
            return self.features[-1]

        current, previous = self.features[-1], self.features[-2]
        current_step, previous_step = self.steps[-1], self.steps[-2]
        spacing = max(float(current_step - previous_step), 1e-8)
        scale = float(step - current_step) / spacing
        return current + scale * (current - previous)

    @torch.compiler.disable
    def _predict_dense(self, step: int) -> torch.Tensor:
        self._fit_dense()
        if self._coef is None or self._shape is None:
            raise RuntimeError("SPECTRUM dense forecaster fit did not produce coefficients.")

        target_step = torch.tensor([step], device=self.features[-1].device, dtype=torch.float32)
        design = self._design(self._tau(target_step)).to(self._coef.dtype)
        return (design @ self._coef).reshape(self._shape)

    @torch.compiler.disable
    def _predict_chunked(self, step: int) -> torch.Tensor:
        self._fit_history_solver()
        if self._history_design is None or self._history_chol is None or self._shape is None:
            raise RuntimeError("SPECTRUM chunked forecaster fit did not produce solver state.")

        feature = self.features[-1]
        target_step = torch.tensor([step], device=feature.device, dtype=torch.float32)
        target_design = self._design(self._tau(target_step)).to(feature.dtype)
        design_t = self._history_design.transpose(0, 1)
        flat_features = [item.reshape(-1) for item in self.features]
        predicted = torch.empty(feature.numel(), device=feature.device, dtype=feature.dtype)

        for start in range(0, feature.numel(), self._CHUNKED_COEFFICIENT_SIZE):
            end = min(start + self._CHUNKED_COEFFICIENT_SIZE, feature.numel())
            feature_chunk = torch.stack([item[start:end] for item in flat_features], dim=0).to(torch.float32)
            coefficient_chunk = torch.cholesky_solve(design_t @ feature_chunk, self._history_chol).to(feature.dtype)
            predicted[start:end] = (target_design @ coefficient_chunk).reshape(-1)

        return predicted.reshape(self._shape)

    @torch.compiler.disable
    def _fit_bounded_slab(self) -> None:
        self._fit_history_solver()
        if self._history_design is None or self._history_chol is None or self._shape is None:
            raise RuntimeError("SPECTRUM bounded forecaster fit did not produce solver state.")
        if self._coef_slab is not None:
            return

        feature = self.features[-1]
        order = self._history_design.shape[1]
        coefficient_bytes_per_element = order * feature.element_size()
        max_cached_elements = self.config.predictor_cache_bytes // max(coefficient_bytes_per_element, 1)
        self._slab_elements = int(min(feature.numel(), max_cached_elements))
        self._coef_slab = torch.empty(
            (order, self._slab_elements), device=feature.device, dtype=feature.dtype
        )
        if self._slab_elements == 0:
            return

        design_t = self._history_design.transpose(0, 1)
        flat_features = [item.reshape(-1) for item in self.features]
        for start in range(0, self._slab_elements, self.config.predictor_chunk_size):
            end = min(start + self.config.predictor_chunk_size, self._slab_elements)
            feature_chunk = torch.stack([item[start:end] for item in flat_features], dim=0).to(torch.float32)
            coefficient_chunk = torch.cholesky_solve(
                design_t @ feature_chunk, self._history_chol
            ).to(feature.dtype)
            self._coef_slab[:, start:end] = coefficient_chunk

    @torch.compiler.disable
    def _predict_bounded(self, step: int) -> torch.Tensor:
        self._fit_bounded_slab()
        if (
            self._coef_slab is None
            or self._history_design is None
            or self._history_chol is None
            or self._shape is None
        ):
            raise RuntimeError("SPECTRUM bounded forecaster fit did not produce bounded state.")

        feature = self.features[-1]
        target_step = torch.tensor([step], device=feature.device, dtype=torch.float32)
        target_design = self._design(self._tau(target_step)).to(feature.dtype)
        flat_features = [item.reshape(-1) for item in self.features]
        predicted = torch.empty(feature.numel(), device=feature.device, dtype=feature.dtype)

        if self._slab_elements:
            predicted[: self._slab_elements] = (target_design @ self._coef_slab).reshape(-1)

        design_t = self._history_design.transpose(0, 1)
        for start in range(self._slab_elements, feature.numel(), self.config.predictor_chunk_size):
            end = min(start + self.config.predictor_chunk_size, feature.numel())
            feature_chunk = torch.stack([item[start:end] for item in flat_features], dim=0).to(torch.float32)
            coefficient_chunk = torch.cholesky_solve(
                design_t @ feature_chunk, self._history_chol
            ).to(feature.dtype)
            predicted[start:end] = (target_design @ coefficient_chunk).reshape(-1)

        return predicted.reshape(self._shape)

    @torch.compiler.disable
    def _predict_fp32_weighted(self, step: int) -> torch.Tensor:
        """Evaluate blended history weights in FP32, rounding only the final result.

        This opt-in route evaluates the FP32 predictor without
        monkeypatching shared methods or retaining a full coefficient tensor.
        """
        self._fit_history_solver()
        if self._history_design is None or self._history_chol is None or self._shape is None:
            raise RuntimeError("SPECTRUM FP32 weighted history solver did not initialize")

        feature = self.features[-1]
        target = torch.tensor([step], device=feature.device, dtype=torch.float32)
        target_design = self._design(self._tau(target)).to(torch.float32)
        design_t = self._history_design.transpose(0, 1)
        ridge_weights = (
            target_design @ torch.cholesky_solve(design_t, self._history_chol)
        ).reshape(-1)

        local_weights = torch.zeros_like(ridge_weights)
        if len(self.features) >= 2:
            delta = max(float(self.steps[-1] - self.steps[-2]), 1e-8)
            scale = float(step - self.steps[-1]) / delta
            local_weights[-2] = -scale
            local_weights[-1] = 1.0 + scale
        else:
            local_weights[-1] = 1.0
        blend = float(self.config.blend_w)
        weights = (1.0 - blend) * local_weights + blend * ridge_weights

        flattened = [item.reshape(-1) for item in self.features]
        output = torch.empty_like(feature.reshape(-1))
        # Preserve chunk size and FP32 summation order to avoid changing
        # rounding behavior; reduction-order changes need separate tests.
        for start in range(0, feature.numel(), self._CHUNKED_COEFFICIENT_SIZE):
            stop = min(start + self._CHUNKED_COEFFICIENT_SIZE, feature.numel())
            accumulated = torch.zeros(stop - start, device=feature.device, dtype=torch.float32)
            for weight, history in zip(weights.tolist(), flattened):
                accumulated.add_(history[start:stop].to(torch.float32), alpha=float(weight))
            output[start:stop] = accumulated.to(feature.dtype)
        return output.reshape(self._shape)

    @torch.compiler.disable
    def predict(self, step: int) -> torch.Tensor:
        if self.config.predictor_backend == "dense":
            predicted = self._predict_dense(step)
        elif self.config.predictor_backend == "chunked":
            predicted = self._predict_chunked(step)
        elif self.config.predictor_backend == "bounded":
            predicted = self._predict_bounded(step)
        elif self.config.predictor_backend == "fp32_weighted":
            return self._predict_fp32_weighted(step)  # Blend already applied to FP32 history weights.
        else:
            raise RuntimeError(f"Unsupported SPECTRUM predictor backend: {self.config.predictor_backend}")

        if self.config.blend_w < 1.0:
            local = self._local_first_order(step)
            predicted = (1.0 - self.config.blend_w) * local + self.config.blend_w * predicted
        return predicted


class SpectrumState(BaseState):
    """Context-local mutable SPECTRUM state shared by all SPECTRUM hooks."""

    def __init__(self, config: SpectrumCacheConfig):
        self.config = config
        self.schedule = SpectrumSchedule(config)
        self.forecaster = SpectrumForecaster(config)
        self.reset()

    def reset(self) -> None:
        self.schedule.reset()
        self.forecaster.reset()
        self._reset_coordinate_provenance()
        self.step_index = -1
        self.should_compute = True
        self.bypass = False
        self.bypass_latched = False
        self.prediction_failure_latched = False
        self.prediction_failure_latched_at: int | None = None
        self.predict_failures: list[dict[str, Any]] = []
        self.fallback_steps: list[int] = []
        self.compute_steps: list[int] = []
        self.forecast_steps: list[int] = []
        self.peak_history_bytes = 0

    def _reset_coordinate_provenance(self) -> None:
        self.coordinate_provenance_source: str | None = None
        self.coordinate_runtime_num_inference_steps: int | None = None
        self.coordinate_last_step_index: int | None = None
        self.coordinate_failure_latched = False
        self.coordinate_failure_latched_at: int | None = None
        self.coordinate_failures: list[dict[str, Any]] = []

    def coordinate_summary(self) -> dict[str, Any]:
        return {
            "coordinate_policy": self.config.coordinate_policy,
            "provenance_source": self.coordinate_provenance_source,
            "configured_num_inference_steps": int(self.config.num_inference_steps),
            "runtime_num_inference_steps": self.coordinate_runtime_num_inference_steps,
            "last_logical_step_index": self.coordinate_last_step_index,
            "failure_latched": self.coordinate_failure_latched,
            "failure_latched_at": self.coordinate_failure_latched_at,
            "failures": list(self.coordinate_failures),
        }

    def _fail_closed_coordinate_provenance(self, reason: str) -> bool:
        logical_step = max(int(self.step_index), 0)
        if not self.coordinate_failure_latched:
            self.coordinate_failure_latched = True
            self.coordinate_failure_latched_at = logical_step
        record = {"step": logical_step, "reason": str(reason)}
        if record not in self.coordinate_failures:
            self.coordinate_failures.append(record)
        self.should_compute = True
        self._reset_prediction_history()
        return False

    def _validate_coordinate_provenance(
        self,
        *,
        logical_step_index: int | None,
        runtime_num_inference_steps: int | None,
        provenance_source: str | None,
        allow_repeat_logical_step: bool = False,
    ) -> bool:
        if self.config.coordinate_policy not in {
            "runtime_index_normalized",
            "runtime_horizon_normalized",
        }:
            return True
        if self.coordinate_failure_latched:
            return False
        if logical_step_index is None:
            return self._fail_closed_coordinate_provenance("logical step provenance is missing")
        if runtime_num_inference_steps is None:
            return self._fail_closed_coordinate_provenance("runtime logical step count is missing")
        if not isinstance(provenance_source, str) or not provenance_source:
            return self._fail_closed_coordinate_provenance("coordinate provenance source is missing")
        if isinstance(logical_step_index, bool) or not isinstance(logical_step_index, int):
            return self._fail_closed_coordinate_provenance("logical step index must be an integer")
        if isinstance(runtime_num_inference_steps, bool) or not isinstance(runtime_num_inference_steps, int):
            return self._fail_closed_coordinate_provenance("runtime logical step count must be an integer")
        if runtime_num_inference_steps < 1:
            return self._fail_closed_coordinate_provenance("runtime logical step count must be >= 1")
        if logical_step_index < 0 or logical_step_index >= runtime_num_inference_steps:
            return self._fail_closed_coordinate_provenance(
                f"logical step {logical_step_index} outside runtime range {runtime_num_inference_steps}"
            )
        if runtime_num_inference_steps != self.config.num_inference_steps:
            return self._fail_closed_coordinate_provenance(
                f"runtime logical step count {runtime_num_inference_steps} != configured "
                f"{self.config.num_inference_steps}"
            )
        if logical_step_index != self.step_index:
            return self._fail_closed_coordinate_provenance(
                f"logical step provenance {logical_step_index} != route-owned logical step {self.step_index}"
            )
        if self.coordinate_provenance_source is not None and provenance_source != self.coordinate_provenance_source:
            return self._fail_closed_coordinate_provenance(
                f"coordinate provenance source changed {self.coordinate_provenance_source!r}->{provenance_source!r}"
            )
        if (
            self.coordinate_runtime_num_inference_steps is not None
            and runtime_num_inference_steps != self.coordinate_runtime_num_inference_steps
        ):
            return self._fail_closed_coordinate_provenance(
                f"runtime logical step count changed {self.coordinate_runtime_num_inference_steps}->"
                f"{runtime_num_inference_steps}"
            )

        previous = self.coordinate_last_step_index
        if previous is None:
            if logical_step_index != 0:
                return self._fail_closed_coordinate_provenance(
                    f"logical step provenance must start at 0, got {logical_step_index}"
                )
        elif allow_repeat_logical_step:
            if logical_step_index not in {previous, previous + 1}:
                return self._fail_closed_coordinate_provenance(
                    f"non-monotonic dual-lane logical step provenance {previous}->{logical_step_index}"
                )
        elif logical_step_index != previous + 1:
            return self._fail_closed_coordinate_provenance(
                f"non-monotonic logical step provenance {previous}->{logical_step_index}"
            )

        self.coordinate_provenance_source = provenance_source
        self.coordinate_runtime_num_inference_steps = runtime_num_inference_steps
        if previous is None or logical_step_index > previous:
            self.coordinate_last_step_index = logical_step_index
        return True

    def start_step(
        self,
        *,
        logical_step_index: int | None = None,
        runtime_num_inference_steps: int | None = None,
        provenance_source: str | None = None,
    ) -> None:
        self.step_index += 1
        if self.step_index >= self.config.num_inference_steps:
            if self.config.coordinate_policy == "legacy_fixed_max":
                raise ValueError(
                    f"SPECTRUM received denoising step {self.step_index}, but config expects "
                    f"{self.config.num_inference_steps} steps. Reset the cache state or use a matching config."
                )
            self._fail_closed_coordinate_provenance(
                f"route-owned logical step {self.step_index} outside configured inference-step range "
                f"{self.config.num_inference_steps}"
            )
        elif self.config.coordinate_policy in {
            "runtime_index_normalized",
            "runtime_horizon_normalized",
        }:
            self._validate_coordinate_provenance(
                logical_step_index=logical_step_index,
                runtime_num_inference_steps=runtime_num_inference_steps,
                provenance_source=provenance_source,
            )

        if self.coordinate_failure_latched:
            self.should_compute = True
            self.compute_steps.append(self.step_index)
            return

        if self.prediction_failure_latched:
            self.should_compute = True
            self.compute_steps.append(self.step_index)
            return

        self.should_compute = self.schedule.decide(self.step_index)
        target = self.compute_steps if self.should_compute else self.forecast_steps
        target.append(self.step_index)

    def fail_closed_prediction(self, error: Exception) -> None:
        reason = f"{type(error).__name__}: {error}"
        if not self.prediction_failure_latched:
            self.prediction_failure_latched = True
            self.prediction_failure_latched_at = int(self.step_index)
        self.predict_failures.append({"step": int(self.step_index), "error": reason})
        self.fallback_steps.append(int(self.step_index))
        self.should_compute = True
        # Once forecasting has failed, discard the old fit/history before the real
        # current step is allowed to seed a fresh, non-contaminated history.
        self._reset_prediction_history()

    def _reset_prediction_history(self) -> None:
        self.forecaster.reset()

    def record_real_feature(self, image_feature: torch.Tensor) -> None:
        if self.coordinate_failure_latched:
            return
        self.forecaster.update(self.step_index, image_feature)
        self.peak_history_bytes = max(self.peak_history_bytes, self.forecaster.history_bytes())

    def predict(self) -> torch.Tensor:
        if self.coordinate_failure_latched:
            raise RuntimeError("SPECTRUM coordinate provenance is fail-closed for this run.")
        return self.forecaster.predict(self.step_index)


class SpectrumFlux2State(BaseState):
    """Context-local mutable state for the FLUX.2 Klein SPECTRUM adapter."""

    def __init__(self, config: SpectrumCacheConfig):
        self.config = config
        self.schedule = SpectrumSchedule(config)
        self.forecaster = SpectrumForecaster(config)
        self.reset()

    def reset(self) -> None:
        self.schedule.reset()
        self.forecaster.reset()
        self.step_index = -1
        self.should_compute = True
        self.record_real_feature_enabled = False
        self.guard_latched = False
        self.guard_latched_at: int | None = None
        self.guard_reasons: list[dict[str, Any]] = []
        self.signature: dict[str, Any] | None = None
        self.compute_steps: list[int] = []
        self.forecast_steps: list[int] = []
        self.records: list[dict[str, Any]] = []
        self.predict_failures: list[dict[str, Any]] = []
        self.peak_history_bytes = 0

    def latch(self, reason: str) -> None:
        if not self.guard_latched:
            self.guard_latched = True
            self.guard_latched_at = int(self.step_index)
        record = {"step": int(self.step_index), "reason": str(reason)}
        if record not in self.guard_reasons:
            self.guard_reasons.append(record)

    def start_call(self, signature: dict[str, Any]) -> None:
        self.step_index += 1
        if self.step_index >= self.config.num_inference_steps:
            self.latch(
                f"logical step {self.step_index} outside configured inference-step range "
                f"{self.config.num_inference_steps}"
            )

        if self.signature is None:
            self.signature = signature
        elif self.signature != signature:
            self.latch("context-local input signature changed")

        if self.guard_latched:
            self.should_compute = True
            return

        self.should_compute = bool(self.schedule.decide(self.step_index))
        target = self.compute_steps if self.should_compute else self.forecast_steps
        target.append(self.step_index)

    def record_real_feature(self, feature: torch.Tensor) -> None:
        self.forecaster.update(self.step_index, feature)
        self.peak_history_bytes = max(self.peak_history_bytes, self.forecaster.history_bytes())

    def can_predict(self) -> bool:
        return bool(self.forecaster.features)

    def predict(self) -> torch.Tensor:
        return self.forecaster.predict(self.step_index)

    def summary(self) -> dict[str, Any]:
        return {
            "guard_latched": self.guard_latched,
            "guard_latched_at": self.guard_latched_at,
            "guard_reasons": list(self.guard_reasons),
            "prediction_call_count": sum(record["predicted_body_used"] for record in self.records),
            "full_call_count": sum(not record["predicted_body_used"] for record in self.records),
            "predict_failures": list(self.predict_failures),
            "compute_steps": list(self.compute_steps),
            "forecast_steps": list(self.forecast_steps),
            "peak_history_bytes": self.peak_history_bytes,
            "records": list(self.records),
        }




class SpectrumQwenImageState(SpectrumState):
    """Per-guidance-lane history and fail-closed state for Qwen image generation."""

    def reset(self) -> None:
        super().reset()
        self.guard_latched = False
        self.guard_latched_at: int | None = None
        self.guard_reasons: list[dict[str, Any]] = []
        self.signature: dict[str, Any] | None = None
        self.records: list[dict[str, Any]] = []

    def latch(self, reason: str) -> None:
        logical_step = max(int(self.step_index) + 1, 0)
        if not self.guard_latched:
            self.guard_latched = True
            self.guard_latched_at = logical_step
        record = {"step": logical_step, "reason": str(reason)}
        if record not in self.guard_reasons:
            self.guard_reasons.append(record)

    def summary(self) -> dict[str, Any]:
        return {
            "coordinate": self.coordinate_summary(),
            "guard_latched": self.guard_latched,
            "guard_latched_at": self.guard_latched_at,
            "guard_reasons": list(self.guard_reasons),
            "prediction_failure_latched": self.prediction_failure_latched,
            "predict_failures": list(self.predict_failures),
            "fallback_steps": list(self.fallback_steps),
            "prediction_call_count": sum(record["predicted_body_used"] for record in self.records),
            "full_call_count": sum(not record["predicted_body_used"] for record in self.records),
            "compute_steps": list(self.compute_steps),
            "forecast_steps": list(self.forecast_steps),
            "peak_history_bytes": self.peak_history_bytes,
            "records": list(self.records),
        }


def _spectrum_tensor_signature(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_spectrum_tensor_signature(item) for item in value)
    if torch.is_tensor(value):
        return (tuple(value.shape), str(value.dtype), str(value.device))
    return type(value).__name__


def _spectrum_tensor_identity(value: Any) -> Any:
    if value is None:
        return None
    if torch.is_tensor(value):
        return (
            int(value.data_ptr()),
            int(value.storage_offset()),
            tuple(value.shape),
            str(value.dtype),
            str(value.device),
        )
    return type(value).__name__



class SpectrumCosmosState(BaseState):
    """Mutable state for the Anima / Cosmos SPECTRUM adapter."""

    def __init__(self, config: SpectrumCacheConfig):
        self.config = config
        self.schedule = SpectrumSchedule(config)
        self.reset()

    def reset(self) -> None:
        self.schedule.reset()
        self.forecasters: dict[str, SpectrumForecaster] = {}
        self.decisions: dict[int, bool] = {}
        self.last_num_conditions: int | None = None
        self.guard_latched = False
        self.guard_latched_at: int | None = None
        self.guard_reasons: list[dict[str, Any]] = []
        self.slot_signatures: dict[str, dict[str, Any]] = {}
        self.current_label: str | None = None
        self.current_step = -1
        self.should_compute = True
        self.bypass = False
        self.compute_steps: list[int] = []
        self.forecast_steps: list[int] = []
        self.records: list[dict[str, Any]] = []
        self.predict_failures: list[dict[str, Any]] = []
        self.peak_history_bytes = 0
        self.coordinate_runtime_source: str | None = None
        self.coordinate_runtime_num_inference_steps: int | None = None
        self.coordinate_last_step_index: int | None = None

    def latch(self, step: int, reason: str) -> None:
        if not self.guard_latched:
            self.guard_latched = True
            self.guard_latched_at = int(step)
        record = {"step": int(step), "reason": str(reason)}
        if record not in self.guard_reasons:
            self.guard_reasons.append(record)

    def _validate_runtime_coordinate_provenance(
        self,
        *,
        step: int,
        runtime_num_inference_steps: int,
        runtime_source: str,
    ) -> None:
        if self.config.coordinate_policy not in {
            "runtime_index_normalized",
            "runtime_horizon_normalized",
        }:
            return
        if runtime_source != "cache_context":
            self.latch(step, "runtime-normalized coordinate policy requires native CacheContext provenance")
            return
        if runtime_num_inference_steps != self.config.num_inference_steps:
            self.latch(
                step,
                f"runtime num_inference_steps {runtime_num_inference_steps} != configured "
                f"{self.config.num_inference_steps}",
            )
            return
        if self.coordinate_runtime_source is not None and runtime_source != self.coordinate_runtime_source:
            self.latch(
                step,
                f"runtime coordinate source changed {self.coordinate_runtime_source!r}->{runtime_source!r}",
            )
        if (
            self.coordinate_runtime_num_inference_steps is not None
            and runtime_num_inference_steps != self.coordinate_runtime_num_inference_steps
        ):
            self.latch(
                step,
                f"runtime num_inference_steps changed {self.coordinate_runtime_num_inference_steps}->"
                f"{runtime_num_inference_steps}",
            )

        previous = self.coordinate_last_step_index
        if previous is None:
            if step != 0:
                self.latch(step, f"runtime-coordinate logical step must start at 0, got {step}")
        elif step != previous + 1:
            self.latch(step, f"non-monotonic runtime-coordinate logical step {previous}->{step}")

        if self.guard_latched:
            return
        self.coordinate_runtime_source = runtime_source
        self.coordinate_runtime_num_inference_steps = int(runtime_num_inference_steps)
        self.coordinate_last_step_index = int(step)

    def prepare_call(
        self,
        *,
        step: int,
        label: str,
        num_conditions: int,
        dynamic_conditioning: bool,
        signature: dict[str, Any],
        runtime_num_inference_steps: int,
        runtime_source: str,
    ) -> None:
        self.current_step = int(step)
        self.current_label = label
        self._validate_runtime_coordinate_provenance(
            step=self.current_step,
            runtime_num_inference_steps=int(runtime_num_inference_steps),
            runtime_source=str(runtime_source),
        )

        if self.current_step < 0 or self.current_step >= self.config.num_inference_steps:
            self.latch(self.current_step, "logical step outside configured inference-step range")
        if dynamic_conditioning:
            self.latch(self.current_step, "dynamic guider/conditioning schedule declared by runtime callback")
        if self.last_num_conditions is not None and num_conditions != self.last_num_conditions:
            self.latch(
                self.current_step,
                f"guider condition-count changed {self.last_num_conditions}->{num_conditions}",
            )
        self.last_num_conditions = int(num_conditions)

        previous_signature = self.slot_signatures.get(label)
        if previous_signature is None:
            self.slot_signatures[label] = signature
        elif previous_signature != signature:
            self.latch(self.current_step, f"conditioning/input signature changed for {label}")

        if self.guard_latched:
            self.should_compute = True
            return

        if self.current_step not in self.decisions:
            self.decisions[self.current_step] = bool(self.schedule.decide(self.current_step))
            target = self.compute_steps if self.decisions[self.current_step] else self.forecast_steps
            target.append(self.current_step)
        self.should_compute = self.decisions[self.current_step]

    def _forecaster(self, label: str) -> SpectrumForecaster:
        forecaster = self.forecasters.get(label)
        if forecaster is None:
            forecaster = SpectrumForecaster(self.config)
            self.forecasters[label] = forecaster
        return forecaster

    def record_real_feature(self, feature: torch.Tensor) -> None:
        if self.current_label is None:
            raise RuntimeError("SPECTRUM Cosmos feature record has no active guider label.")
        forecaster = self._forecaster(self.current_label)
        forecaster.update(self.current_step, feature)
        total = sum(item.history_bytes() for item in self.forecasters.values())
        self.peak_history_bytes = max(self.peak_history_bytes, total)

    def can_predict(self) -> bool:
        if self.current_label is None:
            return False
        return bool(self._forecaster(self.current_label).features)

    def predict(self) -> torch.Tensor:
        if self.current_label is None:
            raise RuntimeError("SPECTRUM Cosmos forecast has no active guider label.")
        return self._forecaster(self.current_label).predict(self.current_step)

    def summary(self) -> dict[str, Any]:
        logical_prediction_steps = sorted(
            {record["logical_step"] for record in self.records if record["predicted_body_used"]}
        )
        return {
            "guard_latched": self.guard_latched,
            "guard_latched_at": self.guard_latched_at,
            "guard_reasons": list(self.guard_reasons),
            "coordinate": {
                "policy": self.config.coordinate_policy,
                "runtime_source": self.coordinate_runtime_source,
                "runtime_num_inference_steps": self.coordinate_runtime_num_inference_steps,
                "last_logical_step_index": self.coordinate_last_step_index,
            },
            "logical_prediction_steps_used": logical_prediction_steps,
            "prediction_call_count": sum(record["predicted_body_used"] for record in self.records),
            "full_call_count": sum(not record["predicted_body_used"] for record in self.records),
            "predict_failures": list(self.predict_failures),
            "compute_steps": list(self.compute_steps),
            "forecast_steps": list(self.forecast_steps),
            "peak_history_bytes": self.peak_history_bytes,
            "records": list(self.records),
        }


class SpectrumCosmosStateManager(StateManager):
    """Context-partitioned Cosmos state with a legacy no-context fallback bucket."""

    _LEGACY_KEY = object()

    def get_state(self):
        if self._context is not None:
            name = self._context.name
            if not isinstance(name, str):
                raise TypeError("Cosmos SPECTRUM native CacheContext name must be a string.")
            if not name.strip():
                raise ValueError("Cosmos SPECTRUM native CacheContext name must be non-empty.")
        else:
            name = self._LEGACY_KEY
        if name not in self._state_cache:
            self._state_cache[name] = self._state_cls(*self._init_args, **self._init_kwargs)
        return self._state_cache[name]

class SpectrumCosmosDenoiserHook(ModelHook):
    """Root adapter for Anima's `CosmosTransformer3DModel`.

    Full-compute steps execute the model's original forward. Forecast steps reproduce only the source-faithful
    pre-block preparation and `norm_out -> proj_out -> unpatchify` tail around a predicted post-block feature.
    Guider ownership is read from native `CacheContext` when available, with the legacy runtime callback retained
    as a fallback. Unsupported or changing legacy conditions latch sticky fail-closed behavior.
    """

    _is_stateful = True

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager

    def _runtime_state(self, config: SpectrumCacheConfig) -> dict[str, Any]:
        context = self.state_manager._context
        if context is not None and context.step_index is not None and context.num_inference_steps is not None:
            if (
                isinstance(context.step_index, bool)
                or not isinstance(context.step_index, int)
                or isinstance(context.num_inference_steps, bool)
                or not isinstance(context.num_inference_steps, int)
            ):
                raise TypeError("Cosmos SPECTRUM native CacheContext step_index and num_inference_steps must be integers.")
            if not isinstance(context.name, str):
                raise TypeError("Cosmos SPECTRUM native CacheContext name must be a string.")
            label = context.name
            if not label.strip():
                raise ValueError("Cosmos SPECTRUM native CacheContext name must be non-empty.")
            return {
                "step": int(context.step_index),
                "num_inference_steps": int(context.num_inference_steps),
                "num_conditions": 1,
                "label": label,
                "dynamic_conditioning": False,
                "runtime_source": "cache_context",
                "timestep": context.timestep,
                "sigma": context.sigma,
            }

        callback = config.cosmos_runtime_state_callback
        if callback is None:
            missing = []
            if context is None or context.step_index is None:
                missing.append("step_index")
            if context is None or context.num_inference_steps is None:
                missing.append("num_inference_steps")
            raise ValueError(
                "Cosmos SPECTRUM requires a complete native CacheContext "
                f"(missing: {', '.join(missing)}) or cosmos_runtime_state_callback."
            )

        runtime = callback()
        if not isinstance(runtime, Mapping):
            raise TypeError("cosmos_runtime_state_callback must return a mapping.")
        required = ("step", "num_inference_steps", "num_conditions", "label")
        missing = [name for name in required if name not in runtime]
        if missing:
            raise ValueError(f"cosmos_runtime_state_callback is missing required keys: {missing}")
        for field in ("step", "num_inference_steps", "num_conditions"):
            if type(runtime[field]) is not int:
                raise TypeError(f"Legacy Cosmos runtime-state {field} must be a Python integer.")
        if runtime["num_conditions"] < 1:
            raise ValueError("Legacy Cosmos num_conditions must be >= 1.")
        label = str(runtime["label"])
        if label not in {"cond", "uncond"}:
            raise ValueError(f"Legacy Cosmos runtime-state label must be 'cond' or 'uncond', got {label!r}.")
        runtime = dict(runtime)
        runtime["runtime_source"] = "legacy_callback"
        return runtime

    def _record(self, state: SpectrumCosmosState, predicted: bool, fallback_reason: str | None = None) -> None:
        state.records.append(
            {
                "logical_step": state.current_step,
                "guider_label": state.current_label,
                "scheduled_full_compute": bool(state.should_compute),
                "predicted_body_used": bool(predicted),
                "guard_latched": bool(state.guard_latched),
                "fallback_reason": fallback_reason,
            }
        )

    def new_forward(
        self,
        module: torch.nn.Module,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        block_controlnet_hidden_states: list[torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        fps: int | None = None,
        condition_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        return_dict: bool = True,
    ):
        from torchvision import transforms

        from ..models.modeling_outputs import Transformer2DModelOutput

        def _i03_call_original():
            return self.fn_ref.original_forward(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                block_controlnet_hidden_states=block_controlnet_hidden_states,
                attention_mask=attention_mask,
                fps=fps,
                condition_mask=condition_mask,
                padding_mask=padding_mask,
                return_dict=return_dict,
            )

        state: SpectrumCosmosState = self.state_manager.get_state()
        runtime = self._runtime_state(state.config)
        step = int(runtime["step"])
        num_inference_steps = int(runtime["num_inference_steps"])
        num_conditions = int(runtime["num_conditions"])
        label = str(runtime["label"])
        dynamic_conditioning = bool(runtime.get("dynamic_conditioning", False))

        if num_inference_steps != state.config.num_inference_steps:
            state.latch(
                step,
                f"runtime num_inference_steps {num_inference_steps} != configured {state.config.num_inference_steps}",
            )
        if torch.is_grad_enabled() or module.training:
            state.latch(step, "autograd/training entry")
        if block_controlnet_hidden_states is not None:
            state.latch(step, "block_controlnet_hidden_states present")
        if condition_mask is not None:
            state.latch(step, "condition_mask present")
        if fps is not None:
            state.latch(step, "video/fps path is not qualified by the Anima adapter")
        if isinstance(encoder_hidden_states, tuple):
            state.latch(step, "tuple/image-context encoder_hidden_states path is not qualified")

        signature = {
            "timestep": _spectrum_tensor_signature(timestep),
            "encoder": _spectrum_tensor_signature(encoder_hidden_states),
            "attention_mask": _spectrum_tensor_signature(attention_mask),
            "padding_mask": _spectrum_tensor_signature(padding_mask),
            "input": _spectrum_tensor_signature(hidden_states),
        }
        state.prepare_call(
            step=step,
            label=label,
            num_conditions=num_conditions,
            dynamic_conditioning=dynamic_conditioning,
            signature=signature,
            runtime_num_inference_steps=num_inference_steps,
            runtime_source=str(runtime["runtime_source"]),
        )

        if state.guard_latched:
            state.bypass = True
            try:
                output = _i03_call_original()
            finally:
                state.bypass = False
            self._record(state, predicted=False)
            return output

        if state.should_compute or not state.can_predict():
            output = _i03_call_original()
            self._record(state, predicted=False)
            return output

        try:
            predicted = state.predict()
            if not torch.isfinite(predicted).all():
                raise FloatingPointError("non-finite predicted Cosmos body feature")
        except Exception as error:
            fallback_reason = f"{type(error).__name__}: {error}"
            state.predict_failures.append(
                {"step": step, "label": label, "error": fallback_reason}
            )
            state.latch(step, "forecast failure; fail closed")
            state.should_compute = True
            output = _i03_call_original()
            self._record(state, predicted=False, fallback_reason=fallback_reason)
            return output

        unwrapped = unwrap_module(module)
        batch_size, _, num_frames, height, width = hidden_states.shape

        if unwrapped.config.concat_padding_mask:
            if padding_mask is None:
                raise ValueError("Cosmos SPECTRUM requires padding_mask when concat_padding_mask is enabled.")
            padding_mask_resized = transforms.functional.resize(
                padding_mask,
                list(hidden_states.shape[-2:]),
                interpolation=transforms.InterpolationMode.NEAREST,
            )
            hidden_states = torch.cat(
                [
                    hidden_states,
                    padding_mask_resized.unsqueeze(2).repeat(batch_size, 1, num_frames, 1, 1),
                ],
                dim=1,
            )

        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)

        # Preserve the source forward's preparation path even though the expensive block stack is skipped.
        unwrapped.rope(hidden_states, fps=fps)
        if unwrapped.config.extra_pos_embed_type:
            unwrapped.learnable_pos_embed(hidden_states)

        p_t, p_h, p_w = unwrapped.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w
        patch_hidden_states = unwrapped.patch_embed(hidden_states).flatten(1, 3)

        if timestep.ndim == 1:
            temb, embedded_timestep = unwrapped.time_embed(patch_hidden_states, timestep)
        elif timestep.ndim == 5:
            if tuple(timestep.shape) != (batch_size, 1, num_frames, 1, 1):
                raise ValueError(f"Unexpected Cosmos timestep shape {tuple(timestep.shape)}")
            flat_timestep = timestep.flatten()
            temb, embedded_timestep = unwrapped.time_embed(patch_hidden_states, flat_timestep)
            temb, embedded_timestep = (
                value.view(batch_size, post_patch_num_frames, 1, 1, -1)
                .expand(-1, -1, post_patch_height, post_patch_width, -1)
                .flatten(1, 3)
                for value in (temb, embedded_timestep)
            )
        else:
            raise ValueError(f"Unexpected Cosmos timestep ndim {timestep.ndim}")

        hidden_states = unwrapped.norm_out(predicted, embedded_timestep, temb)
        hidden_states = unwrapped.proj_out(hidden_states)
        hidden_states = hidden_states.unflatten(2, (p_h, p_w, p_t, -1))
        hidden_states = hidden_states.unflatten(
            1, (post_patch_num_frames, post_patch_height, post_patch_width)
        )
        hidden_states = hidden_states.permute(0, 7, 1, 6, 2, 4, 3, 5)
        hidden_states = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        self._record(state, predicted=True)
        if not return_dict:
            return (hidden_states,)
        return Transformer2DModelOutput(sample=hidden_states)

    def reset_state(self, module: torch.nn.Module):
        self.state_manager.reset()
        return module


class SpectrumCosmosFeatureHook(ModelHook):
    """Record the real post-`transformer_blocks` feature at the `norm_out` boundary."""

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager

    def pre_forward(self, module: torch.nn.Module, *args, **kwargs):
        state: SpectrumCosmosState = self.state_manager.get_state()
        if state.bypass or not state.should_compute:
            return args, kwargs
        if args:
            feature = args[0]
        else:
            feature = kwargs.get("hidden_states")
        if feature is None:
            raise RuntimeError("SPECTRUM Cosmos feature hook could not locate norm_out input.")
        state.record_real_feature(feature)
        return args, kwargs


class SpectrumUNetDenoiserHook(ModelHook):
    """Root SPECTRUM hook for UNet2DConditionModel / SDXL-style denoisers.

    Full-compute steps run the original UNet forward. Forecast steps skip the expensive
    down/mid/up body and execute only the source-faithful post-feature tail
    ``conv_norm_out -> conv_act -> conv_out``. Unsupported conditioning and autograd
    paths fail closed to the original forward without advancing SPECTRUM state. Classic
    ControlNet down/mid residual pairs are eligible only with the explicit config opt-in.
    """

    _is_stateful = True

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager
        self._argument_indices: dict[str, int] = {}
        self._module_ref: torch.nn.Module | None = None

    def initialize_hook(self, module: torch.nn.Module):
        self._module_ref = module
        parameters = list(inspect.signature(unwrap_module(module).__class__.forward).parameters)[1:]
        names = (
            "sample",
            *_UNET_RESIDUAL_ARGUMENTS,
            "added_cond_kwargs",
            "cross_attention_kwargs",
            "return_dict",
        )
        self._argument_indices = {name: parameters.index(name) for name in names if name in parameters}
        return module

    def _get_argument(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name in kwargs:
            return kwargs[name]
        index = self._argument_indices.get(name)
        if index is not None and index < len(args):
            return args[index]
        return None

    def _ip_adapter_scale_signature(self) -> tuple[tuple[str, str], ...]:
        if self._module_ref is None:
            return ()
        unwrapped = unwrap_module(self._module_ref)
        processors = getattr(unwrapped, "attn_processors", {})
        return tuple(
            (name, repr(getattr(processor, "scale")))
            for name, processor in sorted(processors.items())
            if hasattr(processor, "scale")
        )

    def _should_bypass(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        state: SpectrumState = self.state_manager.get_state()
        if state.bypass_latched:
            return True

        def latch() -> bool:
            state.bypass_latched = True
            return True

        if torch.is_grad_enabled():
            return latch()

        down_residuals = self._get_argument("down_block_additional_residuals", args, kwargs)
        mid_residual = self._get_argument("mid_block_additional_residual", args, kwargs)
        intrablock_residuals = self._get_argument("down_intrablock_additional_residuals", args, kwargs)
        added_cond_kwargs = self._get_argument("added_cond_kwargs", args, kwargs)
        sample = self._get_argument("sample", args, kwargs)

        # Pipeline callbacks can change the denoiser batch/shape mid-trajectory.
        # Forecast history from the previous shape must never be reused.
        if torch.is_tensor(sample):
            sample_shape = tuple(sample.shape)
            previous_shape = getattr(state, "_unet_sample_shape", None)
            if previous_shape is None:
                state._unet_sample_shape = sample_shape
            elif previous_shape != sample_shape:
                return latch()

        has_down = down_residuals is not None
        has_mid = mid_residual is not None
        has_controlnet = has_down or has_mid
        has_t2i_adapter = intrablock_residuals is not None
        has_ip_adapter = isinstance(added_cond_kwargs, dict) and "image_embeds" in added_cond_kwargs

        # Partial/legacy ControlNet residual forms are never eligible.
        if has_controlnet and not (has_down and has_mid):
            return latch()

        # Each validated conditioning family has a separate opt-in. Keep unvalidated
        # mixed special-conditioning compositions fail-closed even if every individual
        # family was enabled independently.
        active_special_paths = int(has_controlnet) + int(has_t2i_adapter) + int(has_ip_adapter)
        if active_special_paths > 1:
            return latch()

        if has_controlnet and not state.config.allow_unet_controlnet_residuals:
            return latch()

        # T2I-Adapter can stop passing intrablock residuals partway through one
        # denoising trajectory when adapter_conditioning_factor < 1. If it is not
        # explicitly enabled, latch bypass for the whole run so SPECTRUM cannot
        # start midway after the residuals disappear.
        if has_t2i_adapter and not state.config.allow_unet_t2i_adapter_residuals:
            return latch()

        if has_ip_adapter and not state.config.allow_unet_ip_adapter_image_embeds:
            return latch()

        # IP-Adapter cutoff callbacks mutate attention-processor scales while keeping
        # image_embeds present. Forecasting across that discontinuity is unsafe.
        if has_ip_adapter:
            current_ip_scale_signature = self._ip_adapter_scale_signature()
            previous_ip_scale_signature = getattr(state, "_ip_adapter_scale_signature", None)
            if previous_ip_scale_signature is None:
                state._ip_adapter_scale_signature = current_ip_scale_signature
            elif previous_ip_scale_signature != current_ip_scale_signature:
                return latch()

        # A non-default PEFT scale is applied/unapplied inside the original UNet forward.
        # Forecasting at the root would skip that lifecycle, so keep the whole run fail-closed.
        cross_attention_kwargs = self._get_argument("cross_attention_kwargs", args, kwargs)
        if isinstance(cross_attention_kwargs, dict) and cross_attention_kwargs.get("scale", 1.0) != 1.0:
            return latch()

        return False

    def new_forward(self, module: torch.nn.Module, *args, **kwargs):
        from ..models.unets.unet_2d_condition import UNet2DConditionOutput

        state: SpectrumState = self.state_manager.get_state()
        if self._should_bypass(args, kwargs):
            state.bypass = True
            try:
                return self.fn_ref.original_forward(*args, **kwargs)
            finally:
                state.bypass = False

        if state.config.coordinate_policy == "runtime_index_normalized":
            context = self.state_manager.context
            state.start_step(
                logical_step_index=context.step_index,
                runtime_num_inference_steps=context.num_inference_steps,
                provenance_source=f"cache_context:{context.name}",
            )
        else:
            state.start_step()
        if state.should_compute:
            return self.fn_ref.original_forward(*args, **kwargs)

        try:
            predicted = state.predict()
            if not torch.is_tensor(predicted):
                raise TypeError("SPECTRUM predictor did not return a tensor.")
            expected_shape = state.forecaster._shape
            if expected_shape is None or predicted.shape != expected_shape:
                raise ValueError(
                    f"SPECTRUM predicted UNet feature shape {predicted.shape} does not match history shape "
                    f"{expected_shape}."
                )
            if not torch.isfinite(predicted).all():
                raise FloatingPointError("SPECTRUM predicted UNet feature contains non-finite values.")

            unwrapped = unwrap_module(module)
            if unwrapped.conv_norm_out is not None:
                predicted = unwrapped.conv_norm_out(predicted)
                predicted = unwrapped.conv_act(predicted)
            predicted = unwrapped.conv_out(predicted)
        except Exception as error:
            state.fail_closed_prediction(error)
            return self.fn_ref.original_forward(*args, **kwargs)

        return_dict = self._get_argument("return_dict", args, kwargs)
        if return_dict is False:
            return (predicted,)
        return UNet2DConditionOutput(sample=predicted)

    def reset_state(self, module: torch.nn.Module):
        self.state_manager.reset()
        return module


class SpectrumUNetFeatureHook(ModelHook):
    """Record the real UNet feature immediately before ``conv_norm_out``."""

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager

    def pre_forward(self, module: torch.nn.Module, *args, **kwargs):
        state: SpectrumState = self.state_manager.get_state()
        if state.bypass:
            return args, kwargs
        if state.should_compute:
            if args:
                feature = args[0]
            else:
                feature = kwargs.get("input")
            if feature is None:
                raise RuntimeError("SPECTRUM UNet feature hook could not locate conv_norm_out input.")
            state.record_real_feature(feature)
        return args, kwargs


class SpectrumFlux3DenoiserHook(ModelHook):
    """Base FLUX.3 image-only forecast at the pre-norm_out image-token feature boundary.

    Uses native per-guider CacheContext and the existing per-label schedule/forecaster.
    Training, unsupported LoRA scaling and context-less calls compute normally. Base and
    distilled image conditioning each require a separate explicit opt-in and stable
    reference-token identities across the denoising run.
    """

    _is_stateful = True

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager

    def new_forward(
        self,
        module: torch.nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        image_cond_hidden_states: torch.Tensor | None = None,
        image_cond_ids: torch.Tensor | None = None,
        target_timestep: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ):
        kwargs = dict(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            image_cond_hidden_states=image_cond_hidden_states,
            image_cond_ids=image_cond_ids,
            target_timestep=target_timestep,
            attention_kwargs=attention_kwargs,
            return_dict=return_dict,
        )

        def original():
            return self.fn_ref.original_forward(**kwargs)

        context = self.state_manager._context
        if context is None or context.step_index is None or context.num_inference_steps is None:
            return original()
        if (type(context.step_index) is not int or type(context.num_inference_steps) is not int
                or not isinstance(context.name, str) or not context.name.strip()):
            return original()

        state: SpectrumCosmosState = self.state_manager.get_state()
        step = context.step_index
        is_distilled = bool(module.config.flow_map)
        has_image_conditioning = image_cond_hidden_states is not None or image_cond_ids is not None
        allow_reference = (
            state.config.allow_flux3_distilled_image_conditioned if is_distilled
            else state.config.allow_flux3_image_conditioned
        )
        unsupported_conditioning = has_image_conditioning and not allow_reference
        if (torch.is_grad_enabled() or module.training or unsupported_conditioning
                or (target_timestep is None) == is_distilled or attention_kwargs
                or getattr(module, "peft_config", None)):
            state.latch(step, "FLUX.3 unsupported generation path or training")
        if context.num_inference_steps != state.config.num_inference_steps:
            state.latch(step, "FLUX.3 inference step count changed")

        state.prepare_call(
            step=step,
            label=context.name,
            num_conditions=1,
            dynamic_conditioning=False,
            signature={
                "latent": _spectrum_tensor_signature(hidden_states),
                "encoder": _spectrum_tensor_identity(encoder_hidden_states),
                "timestep": _spectrum_tensor_signature(timestep),
                "target_timestep": _spectrum_tensor_signature(target_timestep),
                "image_ids": _spectrum_tensor_identity(img_ids),
                "text_ids": _spectrum_tensor_identity(txt_ids),
                "reference_tokens": _spectrum_tensor_identity(image_cond_hidden_states),
                "reference_token_version": image_cond_hidden_states._version if torch.is_tensor(image_cond_hidden_states) else None,
                "reference_ids": _spectrum_tensor_identity(image_cond_ids),
                "reference_ids_version": image_cond_ids._version if torch.is_tensor(image_cond_ids) else None,
            },
            runtime_num_inference_steps=context.num_inference_steps,
            runtime_source="cache_context",
        )

        if state.guard_latched:
            state.bypass = True
            try:
                result = original()
            finally:
                state.bypass = False
            self._record(state, predicted=False)
            return result
        if state.should_compute or not state.can_predict():
            result = original()
            self._record(state, predicted=False)
            return result

        try:
            predicted = state.predict()
            if predicted.shape != (hidden_states.shape[0], hidden_states.shape[1], module.inner_dim):
                raise ValueError("FLUX.3 forecast feature shape mismatch")
            if not torch.isfinite(predicted).all():
                raise FloatingPointError("non-finite FLUX.3 forecast")
        except Exception as error:
            state.latch(step, f"FLUX.3 forecast failed: {type(error).__name__}: {error}")
            state.should_compute = True
            state.bypass = True
            try:
                result = original()
            finally:
                state.bypass = False
            self._record(state, predicted=False)
            return result

        # Preserve the upstream final timestep-modulated projection; skip only transformer blocks.
        dtype = hidden_states.dtype
        image_temb = module.time_proj(timestep.to(dtype) * 1000)
        image_temb = module.timestep_embedder(image_temb.to(dtype))[:, None, :]
        if is_distilled:
            # Match Flux3Transformer2DModel.forward: the flow-map target timestep
            # modulates the output head as well as the transformer blocks.
            target_temb = module.time_proj(target_timestep.to(dtype) * 1000)
            target_temb = module.target_timestep_embedder(target_temb.to(dtype))[:, None, :]
            image_temb = image_temb + target_temb
        image_temb = image_temb.expand(hidden_states.shape[0], hidden_states.shape[1], -1)
        predicted = module.norm_out(predicted, image_temb)
        output = module.proj_out(predicted)
        self._record(state, predicted=True)
        if not return_dict:
            return (output,)
        from ..models.modeling_outputs import Transformer2DModelOutput

        return Transformer2DModelOutput(sample=output)

    @staticmethod
    def _record(state: SpectrumCosmosState, *, predicted: bool) -> None:
        state.records.append({"logical_step": state.current_step, "guider_label": state.current_label,
                              "predicted_body_used": predicted})

    def reset_state(self, module: torch.nn.Module):
        self.state_manager.reset()
        return module


class SpectrumFlux3FeatureHook(ModelHook):
    """Capture the actual image-token feature immediately before the final normalization."""

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager

    def pre_forward(self, module: torch.nn.Module, *args, **kwargs):
        if self.state_manager._context is None:
            return args, kwargs
        state: SpectrumCosmosState = self.state_manager.get_state()
        if not state.bypass and state.should_compute and not state.guard_latched:
            feature = args[0] if args else kwargs.get("hidden_states")
            if feature is None:
                raise RuntimeError("FLUX.3 norm_out did not receive image features")
            state.record_real_feature(feature)
        return args, kwargs



def _qwen_block_inputs(
    metadata: TransformerBlockMetadata, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    hidden_states = metadata._get_parameter_from_args_kwargs(metadata.hidden_states_argument_name, args, kwargs)
    encoder_hidden_states = None
    if metadata.return_encoder_hidden_states_index is not None:
        encoder_hidden_states = metadata._get_parameter_from_args_kwargs(
            metadata.encoder_hidden_states_argument_name, args, kwargs
        )
    return hidden_states, encoder_hidden_states


def _qwen_block_output(
    metadata: TransformerBlockMetadata, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    output = [None, None]
    output[metadata.return_hidden_states_index] = hidden_states
    output[metadata.return_encoder_hidden_states_index] = encoder_hidden_states
    return tuple(output)


class SpectrumQwenHeadBlockHook(ModelHook):
    """Advance the Qwen denoising schedule and predict the image stream at its first block."""

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager
        self._metadata: TransformerBlockMetadata | None = None

    def initialize_hook(self, module: torch.nn.Module):
        self._metadata = TransformerBlockRegistry.get(unwrap_module(module).__class__)
        return module

    def new_forward(self, module: torch.nn.Module, *args, **kwargs):
        state: SpectrumQwenImageState = self.state_manager.get_state()
        if state.bypass:
            return self.fn_ref.original_forward(*args, **kwargs)
        if self._metadata is None:
            raise RuntimeError("SPECTRUM Qwen head-block metadata is unavailable.")

        hidden_states, encoder_hidden_states = _qwen_block_inputs(self._metadata, args, kwargs)
        context = self.state_manager.context
        state.start_step(
            logical_step_index=context.step_index,
            runtime_num_inference_steps=context.num_inference_steps,
            provenance_source="cache_context",
        )
        if state.should_compute:
            return self.fn_ref.original_forward(*args, **kwargs)

        try:
            predicted = state.predict()
            if not torch.is_tensor(predicted):
                raise TypeError("SPECTRUM Qwen predictor returned a non-tensor.")
            if predicted.shape != hidden_states.shape:
                raise ValueError("SPECTRUM Qwen predicted image-feature shape mismatch.")
            if not torch.isfinite(predicted).all():
                raise FloatingPointError("SPECTRUM Qwen predicted non-finite image features.")
        except Exception as error:
            state.fail_closed_prediction(error)
            return self.fn_ref.original_forward(*args, **kwargs)
        return _qwen_block_output(self._metadata, predicted, encoder_hidden_states)


class SpectrumQwenBlockHook(ModelHook):
    """Skip remaining Qwen blocks on forecast steps; capture the last real image feature."""

    def __init__(self, state_manager: StateManager, is_tail: bool = False):
        super().__init__()
        self.state_manager = state_manager
        self.is_tail = is_tail
        self._metadata: TransformerBlockMetadata | None = None

    def initialize_hook(self, module: torch.nn.Module):
        self._metadata = TransformerBlockRegistry.get(unwrap_module(module).__class__)
        return module

    def new_forward(self, module: torch.nn.Module, *args, **kwargs):
        state: SpectrumQwenImageState = self.state_manager.get_state()
        if state.bypass:
            return self.fn_ref.original_forward(*args, **kwargs)
        if self._metadata is None:
            raise RuntimeError("SPECTRUM Qwen block metadata is unavailable.")

        if state.should_compute:
            output = self.fn_ref.original_forward(*args, **kwargs)
            if self.is_tail:
                feature = output[self._metadata.return_hidden_states_index]
                state.record_real_feature(feature)
            return output

        hidden_states, encoder_hidden_states = _qwen_block_inputs(self._metadata, args, kwargs)
        return _qwen_block_output(self._metadata, hidden_states, encoder_hidden_states)


class SpectrumQwenImageDenoiserHook(ModelHook):
    """Bounded fail-closed adapter for Qwen-Image T2I and single-reference Edit."""

    _is_stateful = True

    def __init__(self, state_manager: StateManager, route: str):
        super().__init__()
        if route not in {"t2i", "edit"}:
            raise ValueError(f"Unsupported SPECTRUM Qwen-Image route: {route}.")
        self.state_manager = state_manager
        self.route = route

    @staticmethod
    def _structure_signature(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return tuple(SpectrumQwenImageDenoiserHook._structure_signature(item) for item in value)
        if torch.is_tensor(value):
            return _spectrum_tensor_signature(value)
        return value

    @staticmethod
    def _standard_t2i_shapes(img_shapes: Any, hidden_states: torch.Tensor) -> bool:
        if not isinstance(img_shapes, (list, tuple)) or len(img_shapes) != hidden_states.shape[0]:
            return False
        for sample_shapes in img_shapes:
            if not isinstance(sample_shapes, (list, tuple)) or len(sample_shapes) != 1:
                return False
            shape = sample_shapes[0]
            if not isinstance(shape, (list, tuple)) or len(shape) != 3:
                return False
            if math.prod(int(value) for value in shape) != hidden_states.shape[1]:
                return False
        return True

    @staticmethod
    def _standard_edit_shapes(img_shapes: Any, hidden_states: torch.Tensor) -> bool:
        if not isinstance(img_shapes, (list, tuple)) or len(img_shapes) != hidden_states.shape[0]:
            return False
        for sample_shapes in img_shapes:
            if not isinstance(sample_shapes, (list, tuple)) or len(sample_shapes) != 2:
                return False
            target_shape, reference_shape = sample_shapes
            if (
                not isinstance(target_shape, (list, tuple))
                or len(target_shape) != 3
                or not isinstance(reference_shape, (list, tuple))
                or len(reference_shape) != 3
            ):
                return False
            if sum(
                math.prod(int(value) for value in shape) for shape in (target_shape, reference_shape)
            ) != hidden_states.shape[1]:
                return False
        return True

    @staticmethod
    def _record(state: SpectrumQwenImageState, predicted: bool, fallback_reason: str | None = None) -> None:
        state.records.append(
            {
                "logical_step": max(int(state.step_index), 0),
                "scheduled_full_compute": bool(state.should_compute),
                "predicted_body_used": bool(predicted),
                "guard_latched": bool(state.guard_latched),
                "fallback_reason": fallback_reason,
            }
        )

    def new_forward(
        self,
        module: torch.nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor = None,
        timestep: torch.Tensor = None,
        img_shapes: list[tuple[int, int, int]] | None = None,
        guidance: torch.Tensor = None,
        attention_kwargs: dict[str, Any] | None = None,
        controlnet_block_samples=None,
        additional_t_cond=None,
        return_dict: bool = True,
    ):
        state: SpectrumQwenImageState = self.state_manager.get_state()
        signature = {
            "hidden_states": _spectrum_tensor_signature(hidden_states),
            "encoder_hidden_states": _spectrum_tensor_signature(encoder_hidden_states),
            "encoder_hidden_states_mask": _spectrum_tensor_signature(encoder_hidden_states_mask),
            "timestep": _spectrum_tensor_signature(timestep),
            "img_shapes": self._structure_signature(img_shapes),
        }
        if state.signature is None:
            state.signature = signature
        elif state.signature != signature:
            state.latch("context-local input signature changed")

        if module.training or torch.is_grad_enabled():
            state.latch(f"autograd/training is not qualified for Qwen-Image {self.route} SPECTRUM")
        if self.route == "t2i":
            if not self._standard_t2i_shapes(img_shapes, hidden_states):
                state.latch("non-standard Qwen-Image T2I shape route is not qualified")
        elif not self._standard_edit_shapes(img_shapes, hidden_states):
            state.latch("Qwen-Image Edit requires exactly one reference latent per sample")
        if timestep is None or not torch.is_tensor(timestep) or timestep.ndim != 1:
            state.latch("non-1D Qwen-Image timestep route is not qualified")
        if guidance is not None:
            state.latch("guidance-distilled Qwen-Image input is not qualified")
        if attention_kwargs:
            state.latch("non-empty Qwen-Image attention_kwargs are not qualified")
        if controlnet_block_samples is not None:
            state.latch("ControlNet Qwen-Image route is not qualified")
        if additional_t_cond is not None:
            state.latch("additional Qwen-Image timestep conditioning is not qualified")

        call_kwargs = {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
            "timestep": timestep,
            "img_shapes": img_shapes,
            "guidance": guidance,
            "attention_kwargs": attention_kwargs,
            "controlnet_block_samples": controlnet_block_samples,
            "additional_t_cond": additional_t_cond,
            "return_dict": return_dict,
        }
        if state.guard_latched:
            state.bypass = True
            reason = state.guard_reasons[-1]["reason"] if state.guard_reasons else "sticky fail-closed guard"
            try:
                output = self.fn_ref.original_forward(**call_kwargs)
            finally:
                state.bypass = False
            self._record(state, predicted=False, fallback_reason=reason)
            return output

        output = self.fn_ref.original_forward(**call_kwargs)
        self._record(state, predicted=not state.should_compute)
        return output

    def reset_state(self, module: torch.nn.Module):
        self.state_manager.reset()
        return module


class SpectrumFlux2DenoiserHook(ModelHook):
    """Root adapter for standard non-distilled FLUX.2 Klein denoising.

    Cache contexts supplied by `Flux2KleinPipeline` own independent `SpectrumFlux2State` instances, so `cond` and
    `uncond` histories remain isolated without an external callback. Forecast steps bypass the expensive input/block
    path and recompute only the source-faithful `time_guidance_embed -> norm_out -> proj_out` tail.

    KV/reference-image routes, guidance-distilled transformer inputs, autograd/training, non-empty attention kwargs,
    and changing context-local structural signatures latch sticky fail-closed behavior.
    """

    _is_stateful = True

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager

    def _record(self, state: SpectrumFlux2State, predicted: bool, fallback_reason: str | None = None) -> None:
        state.records.append(
            {
                "logical_step": state.step_index,
                "scheduled_full_compute": bool(state.should_compute),
                "predicted_body_used": bool(predicted),
                "guard_latched": bool(state.guard_latched),
                "fallback_reason": fallback_reason,
            }
        )

    def new_forward(
        self,
        module: torch.nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        img_ids: torch.Tensor | None = None,
        txt_ids: torch.Tensor | None = None,
        guidance: torch.Tensor | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
        kv_cache: Any = None,
        kv_cache_mode: str | None = None,
        num_ref_tokens: int = 0,
        ref_fixed_timestep: float = 0.0,
    ):
        from ..models.transformers.transformer_flux2 import Flux2Transformer2DModelOutput

        state: SpectrumFlux2State = self.state_manager.get_state()
        signature = {
            "hidden_states": _spectrum_tensor_signature(hidden_states),
            "encoder_hidden_states": _spectrum_tensor_signature(encoder_hidden_states),
            "img_ids": _spectrum_tensor_signature(img_ids),
            "txt_ids": _spectrum_tensor_signature(txt_ids),
            "guidance_is_none": guidance is None,
        }
        state.start_call(signature)

        if torch.is_grad_enabled() or module.training:
            state.latch("autograd/training is not qualified for FLUX.2 SPECTRUM")
        if kv_cache_mode is not None or kv_cache is not None or int(num_ref_tokens) != 0:
            state.latch("KV/reference-token route is not qualified for FLUX.2 SPECTRUM")
        if guidance is not None:
            state.latch("guidance-distilled transformer route is not qualified for FLUX.2 SPECTRUM")
        if isinstance(joint_attention_kwargs, dict) and joint_attention_kwargs:
            state.latch("non-empty joint_attention_kwargs is not qualified for FLUX.2 SPECTRUM")

        if state.guard_latched:
            state.should_compute = True

        if state.should_compute or not state.can_predict():
            state.record_real_feature_enabled = not state.guard_latched
            try:
                output = self.fn_ref.original_forward(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    timestep=timestep,
                    img_ids=img_ids,
                    txt_ids=txt_ids,
                    guidance=guidance,
                    joint_attention_kwargs=joint_attention_kwargs,
                    return_dict=return_dict,
                    kv_cache=kv_cache,
                    kv_cache_mode=kv_cache_mode,
                    num_ref_tokens=num_ref_tokens,
                    ref_fixed_timestep=ref_fixed_timestep,
                )
            finally:
                state.record_real_feature_enabled = False
            self._record(state, predicted=False)
            return output

        try:
            predicted = state.predict()
            if not torch.isfinite(predicted).all():
                raise FloatingPointError("non-finite predicted FLUX.2 body feature")

            tail_timestep = timestep.to(hidden_states.dtype) * 1000
            temb = module.time_guidance_embed(tail_timestep, None)
            output = module.proj_out(module.norm_out(predicted, temb))
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
            state.predict_failures.append({"step": state.step_index, "error": reason})
            state.latch("forecast failure; sticky fail-closed")
            state.record_real_feature_enabled = False
            result = self.fn_ref.original_forward(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timestep,
                img_ids=img_ids,
                txt_ids=txt_ids,
                guidance=guidance,
                joint_attention_kwargs=joint_attention_kwargs,
                return_dict=return_dict,
                kv_cache=kv_cache,
                kv_cache_mode=kv_cache_mode,
                num_ref_tokens=num_ref_tokens,
                ref_fixed_timestep=ref_fixed_timestep,
            )
            self._record(state, predicted=False, fallback_reason=reason)
            return result

        self._record(state, predicted=True)
        if not return_dict:
            return (output,)
        return Flux2Transformer2DModelOutput(sample=output)

    def reset_state(self, module: torch.nn.Module):
        self.state_manager.reset()
        return module


class SpectrumFlux2FeatureHook(ModelHook):
    """Record the post-single-block image feature immediately before FLUX.2 `norm_out`."""

    def __init__(self, state_manager: StateManager):
        super().__init__()
        self.state_manager = state_manager

    def pre_forward(self, module: torch.nn.Module, *args, **kwargs):
        state: SpectrumFlux2State = self.state_manager.get_state()
        if not state.record_real_feature_enabled:
            return args, kwargs

        feature = args[0] if args else kwargs.get("hidden_states")
        if not torch.is_tensor(feature):
            raise RuntimeError("SPECTRUM FLUX.2 feature hook could not locate norm_out input.")
        state.record_real_feature(feature)
        return args, kwargs



def apply_spectrum_cache(module: torch.nn.Module, config: SpectrumCacheConfig) -> None:
    """Install opt-in SPECTRUM on focused and qualified historical family models.

    Historical family adapters are loaded only for their matching model.
    """
    from ..models.transformers.transformer_cosmos import CosmosTransformer3DModel
    from ..models.transformers.transformer_flux3 import Flux3Transformer2DModel
    from ..models.unets.unet_2d_condition import UNet2DConditionModel

    unwrapped = unwrap_module(module)
    # The official MOSS pipeline is an opt-in custom component, not a native
    # Diffusers model class. Resolve it by its guarded architecture signature
    # without importing third-party pipeline code into the core hook module.
    if type(unwrapped).__name__ == "MOSSImageTransformer":
        from .spectrum_moss import apply_spectrum_cache_moss

        apply_spectrum_cache_moss(module, config)
        return

    if isinstance(unwrapped, Flux3Transformer2DModel):
        if unwrapped.config.flow_map and not config.allow_flux3_distilled:
            raise ValueError("SPECTRUM FLUX.3 distilled requires explicit opt-in")
        if config.coordinate_policy not in {"runtime_index_normalized", "runtime_horizon_normalized"}:
            raise ValueError("SPECTRUM FLUX.3 requires runtime-normalized native step coordinates")
        state_manager = SpectrumCosmosStateManager(SpectrumCosmosState, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumFlux3DenoiserHook(state_manager), _SPECTRUM_DENOISER_HOOK
        )
        HookRegistry.check_if_exists_or_initialize(unwrapped.norm_out).register_hook(
            SpectrumFlux3FeatureHook(state_manager), _SPECTRUM_FLUX3_FEATURE_HOOK
        )
        return

    if isinstance(unwrapped, CosmosTransformer3DModel):
        if (unwrapped.config.use_crossattn_projection or unwrapped.config.img_context_dim_in
                or unwrapped.config.controlnet_block_every_n is not None):
            raise ValueError("SPECTRUM Cosmos requires the qualified Anima text-only configuration.")
        state_manager = SpectrumCosmosStateManager(SpectrumCosmosState, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumCosmosDenoiserHook(state_manager), _SPECTRUM_DENOISER_HOOK
        )
        HookRegistry.check_if_exists_or_initialize(unwrapped.norm_out).register_hook(
            SpectrumCosmosFeatureHook(state_manager), _SPECTRUM_COSMOS_FEATURE_HOOK
        )
        return

    # Research reentry of the pinned text-only Wan2.1 T2V 1.3B path.
    # Its block contract differs from the generic image-family adapters.
    from ..models.transformers.transformer_wan import WanTransformer3DModel

    if isinstance(unwrapped, WanTransformer3DModel):
        historical_n = type(config.num_inference_steps) is int and 40 <= config.num_inference_steps <= 60
        research_n = (
            type(config.num_inference_steps) is int
            and 1 <= config.num_inference_steps <= 80
            and not historical_n
            and config in (
                SpectrumCacheConfig.for_wan21_13b_variable(config.num_inference_steps),
                SpectrumCacheConfig.for_wan21_13b_nfe12_anchored_variable(config.num_inference_steps),
            )
        )
        if (
            not (historical_n or research_n)
            or config.coordinate_policy != "runtime_horizon_normalized"
            or config.forecast_step_indices is None
            or config.denoiser_call_topology == "paired_cfg"
        ):
            raise ValueError("Research Wan2.1 1.3B requires an explicit native-context schedule: historical N40–60 or exact N1–80 research native-context.")
        expected = {
            "num_layers": 30,
            "num_attention_heads": 12,
            "attention_head_dim": 128,
            "ffn_dim": 8960,
            "text_dim": 4096,
            "in_channels": 16,
            "out_channels": 16,
            "patch_size": (1, 2, 2),
        }
        observed = {
            name: tuple(getattr(unwrapped.config, name, ())) if name == "patch_size"
            else getattr(unwrapped.config, name, None)
            for name in expected
        }
        if observed != expected or len(unwrapped.blocks) != 30:
            raise ValueError("Research Wan2.1 T2V 1.3B transformer architecture does not match the pinned route.")
        if (
            getattr(unwrapped.config, "image_dim", None) is not None
            or getattr(unwrapped.config, "added_kv_proj_dim", None) is not None
        ):
            raise ValueError("Research Wan SPECTRUM permits text-only T2V, not I2V or special KV conditioning.")

        from .spectrum_wan import SpectrumWanBlockHook, SpectrumWanDenoiserHook, SpectrumWanState

        state_manager = StateManager(SpectrumWanState, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumWanDenoiserHook(state_manager), _SPECTRUM_DENOISER_HOOK
        )
        for index, block in enumerate(unwrapped.blocks):
            HookRegistry.check_if_exists_or_initialize(block).register_hook(
                SpectrumWanBlockHook(state_manager, head=index == 0, tail=index == 29),
                _SPECTRUM_HEAD_BLOCK_HOOK if index == 0 else _SPECTRUM_BLOCK_HOOK,
            )
        return

    if isinstance(unwrapped, UNet2DConditionModel):
        if unwrapped.conv_norm_out is None:
            raise ValueError("SPECTRUM UNet requires the post-body conv_norm_out feature boundary.")
        state_manager = StateManager(SpectrumState, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumUNetDenoiserHook(state_manager), _SPECTRUM_DENOISER_HOOK
        )
        HookRegistry.check_if_exists_or_initialize(unwrapped.conv_norm_out).register_hook(
            SpectrumUNetFeatureHook(state_manager), _SPECTRUM_UNET_FEATURE_HOOK
        )
        return

    # Keep the historical FLUX.1-dev N50 contract; variable-N is a separate research opt-in.
    from ..models.transformers.transformer_flux import FluxTransformer2DModel

    if isinstance(unwrapped, FluxTransformer2DModel):
        if not bool(getattr(unwrapped.config, "guidance_embeds", False)):
            raise ValueError("SPECTRUM FLUX.1 requires FLUX.1-dev (guidance_embeds=True).")
        legacy_50 = (
            config.num_inference_steps == 50
            and config.coordinate_policy == "legacy_fixed_max"
            and config.coordinate_max == 50.0
        )
        variable_opt_in = (
            config.allow_flux1_variable_n is True
            and type(config.num_inference_steps) is int
            and 1 <= config.num_inference_steps <= 80
            and config.predictor_backend in {"dense", "fp32_weighted"}
            and config == SpectrumCacheConfig.for_flux1_dev_variable(
                config.num_inference_steps, predictor_backend=config.predictor_backend
            )
        )
        if not (legacy_50 or variable_opt_in):
            if config.allow_flux1_variable_n is not True:
                raise ValueError("SPECTRUM FLUX.1 requires 50 inference steps and legacy 50-coordinate mapping.")
            raise ValueError("SPECTRUM FLUX.1 requires the legacy N50 profile or explicit variable-N research opt-in.")
        if getattr(unwrapped, "norm_out", None) is None or getattr(unwrapped, "proj_out", None) is None:
            raise ValueError("SPECTRUM FLUX.1 requires norm_out and proj_out.")

        from .spectrum_flux1 import (
            _SPECTRUM_FLUX1_FEATURE_HOOK,
            SpectrumFlux1DenoiserHook,
            SpectrumFlux1FeatureHook,
            SpectrumFlux1State,
        )

        state_manager = StateManager(SpectrumFlux1State, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumFlux1DenoiserHook(state_manager), _SPECTRUM_DENOISER_HOOK
        )
        HookRegistry.check_if_exists_or_initialize(unwrapped.norm_out).register_hook(
            SpectrumFlux1FeatureHook(state_manager), _SPECTRUM_FLUX1_FEATURE_HOOK
        )
        return

    # Keep legacy-family imports below focused-family dispatch to preserve existing paths.
    from ..models.transformers.transformer_flux2 import Flux2Transformer2DModel

    if isinstance(unwrapped, Flux2Transformer2DModel):
        if bool(getattr(unwrapped.config, "guidance_embeds", False)):
            raise ValueError("SPECTRUM FLUX.2 is limited to the non-distilled Klein Base route (guidance_embeds=False).")
        if getattr(unwrapped, "norm_out", None) is None or getattr(unwrapped, "proj_out", None) is None:
            raise ValueError("SPECTRUM FLUX.2 requires norm_out and proj_out.")
        state_manager = StateManager(SpectrumFlux2State, init_args=(config,))
        root_registry = HookRegistry.check_if_exists_or_initialize(module)
        feature_registry = HookRegistry.check_if_exists_or_initialize(unwrapped.norm_out)
        root_registry.register_hook(SpectrumFlux2DenoiserHook(state_manager), _SPECTRUM_DENOISER_HOOK)
        try:
            feature_registry.register_hook(SpectrumFlux2FeatureHook(state_manager), _SPECTRUM_FLUX2_FEATURE_HOOK)
        except BaseException:
            # CacheMixin has not committed _cache_config yet, so disable_cache cannot undo this.
            root_registry.remove_hook(_SPECTRUM_DENOISER_HOOK, recurse=False)
            root_registry.invalidate_child_registries_cache()
            raise
        return

    # Krea 2 Raw paired-CFG and Kroma Turbo OPD single-call share the body adapter.
    from ..models.transformers.transformer_krea2 import Krea2Transformer2DModel

    if isinstance(unwrapped, Krea2Transformer2DModel):
        if config.denoiser_call_topology == "single":
            if config != SpectrumCacheConfig.for_kroma_turbo_opd(config.num_inference_steps):
                raise ValueError("Research Kroma Turbo OPD requires the canonical opt-in N8–12 profile.")
        else:
            if (
                config.denoiser_call_topology != "paired_cfg"
                or config.coordinate_policy != "runtime_horizon_normalized"
                or config.forecast_step_indices is None
            ):
                raise ValueError("Research Krea 2 Raw requires an explicit paired-CFG horizon-normalized profile.")
            if config.num_inference_steps != 52:
                if (
                    not config.allow_krea2_raw_variable_n
                    or config != SpectrumCacheConfig.for_krea2_raw_variable(config.num_inference_steps)
                ):
                    raise ValueError("Research Krea 2 Raw variable N requires the canonical opt-in N1–80 profile.")

        signature = {
            "in_channels": 64,
            "num_layers": 28,
            "attention_head_dim": 128,
            "num_attention_heads": 48,
            "num_key_value_heads": 12,
            "intermediate_size": 16384,
            "timestep_embed_dim": 256,
            "text_hidden_dim": 2560,
            "num_text_layers": 12,
            "text_num_attention_heads": 20,
            "text_num_key_value_heads": 20,
            "text_intermediate_size": 6912,
            "num_layerwise_text_blocks": 2,
            "num_refiner_text_blocks": 2,
            "axes_dims_rope": (32, 48, 48),
            "rope_theta": 1000.0,
            "norm_eps": 1e-5,
        }
        observed = {
            name: tuple(getattr(unwrapped.config, name, ())) if name == "axes_dims_rope"
            else getattr(unwrapped.config, name, None)
            for name in signature
        }
        if observed != signature or len(unwrapped.transformer_blocks) != 28:
            raise ValueError("Research Krea 2 Raw requires the historical standard 28-block architecture.")

        from .spectrum_krea2 import (
            SpectrumKrea2RawBlockHook,
            SpectrumKrea2RawDenoiserHook,
            SpectrumKrea2RawState,
        )

        manager = StateManager(SpectrumKrea2RawState, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumKrea2RawDenoiserHook(manager), _SPECTRUM_DENOISER_HOOK
        )
        for index, block in enumerate(unwrapped.transformer_blocks):
            name = _SPECTRUM_HEAD_BLOCK_HOOK if index == 0 else _SPECTRUM_BLOCK_HOOK
            HookRegistry.check_if_exists_or_initialize(block).register_hook(
                SpectrumKrea2RawBlockHook(manager, head=index == 0, tail=index == 27), name
            )
        return

    # Qwen-Image 2.1 has a distinct native-KV joint-prefill/target-only body.
    # Keep the adapter separate from historical Qwen-Image paths.
    from ..models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

    if isinstance(unwrapped, QwenImage21Transformer2DModel):
        historical_qwen21 = 16 <= config.num_inference_steps <= 40
        experimental_qwen21 = (
            type(config.num_inference_steps) is int
            and 1 <= config.num_inference_steps <= 80
            and not historical_qwen21
            and config == SpectrumCacheConfig.for_qwen_image21_variable(config.num_inference_steps)
        )
        if (
            not (historical_qwen21 or experimental_qwen21)
            or config.coordinate_policy != "runtime_horizon_normalized"
            or config.forecast_step_indices is None
        ):
            raise ValueError("SPECTRUM Qwen-Image 2.1 requires an explicit 16–40-step historical or exact N1–80 research native-KV profile.")
        signature = {"patch_size": 1, "in_channels": 64, "out_channels": 64, "num_layers": 32}
        if any(getattr(unwrapped.config, name, None) != value for name, value in signature.items()):
            raise ValueError("SPECTRUM Qwen-Image 2.1 requires the standard 32-block architecture.")
        if not bool(getattr(unwrapped.config, "causal_condition", False)):
            raise ValueError("SPECTRUM Qwen-Image 2.1 requires causal_condition=True.")
        if len(unwrapped.transformer_blocks) != 32:
            raise ValueError("SPECTRUM Qwen-Image 2.1 requires exactly 32 transformer blocks.")

        from .spectrum_qwenimage21 import SpectrumQwen21DenoiserHook, SpectrumQwen21State

        state_manager = StateManager(SpectrumQwen21State, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumQwen21DenoiserHook(state_manager), _SPECTRUM_DENOISER_HOOK
        )
        return

    # Keep original Qwen import after existing-family dispatch.
    from ..models.transformers.transformer_qwenimage import QwenImageTransformer2DModel

    if isinstance(unwrapped, QwenImageTransformer2DModel):
        historical_qwen = 16 <= config.num_inference_steps <= 40
        experimental_qwen = (
            type(config.num_inference_steps) is int
            and 1 <= config.num_inference_steps <= 80
            and not historical_qwen
            and config == SpectrumCacheConfig.for_qwen_image_variable(config.num_inference_steps)
        )
        if config.coordinate_policy != "runtime_horizon_normalized" or not (historical_qwen or experimental_qwen):
            raise ValueError("SPECTRUM Qwen-Image requires historical N16–40 or exact opt-in N1–80 research profile.")
        common_signature = {
            "patch_size": 2,
            "in_channels": 64,
            "out_channels": 16,
            "num_layers": 60,
            "attention_head_dim": 128,
            "num_attention_heads": 24,
            "joint_attention_dim": 3584,
            "guidance_embeds": False,
            "axes_dims_rope": (16, 56, 56),
        }
        observed_signature = {
            key: tuple(getattr(unwrapped.config, key)) if key == "axes_dims_rope" else getattr(unwrapped.config, key)
            for key in common_signature
        }
        if observed_signature != common_signature or (
            getattr(unwrapped.config, "use_additional_t_cond", False)
            or getattr(unwrapped.config, "use_layer3d_rope", False)
        ):
            raise ValueError(
                "SPECTRUM Qwen-Image accepts only the Qwen-Image-2512 T2I and "
                f"Qwen-Image-Edit-2511 architecture. Observed: {observed_signature}."
            )
        route = "edit" if getattr(unwrapped.config, "zero_cond_t", False) else "t2i"
        blocks = list(unwrapped.transformer_blocks)
        if len(blocks) != 60:
            raise ValueError("SPECTRUM Qwen-Image requires exactly 60 transformer blocks.")

        state_manager = StateManager(SpectrumQwenImageState, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumQwenImageDenoiserHook(state_manager, route), _SPECTRUM_DENOISER_HOOK
        )
        HookRegistry.check_if_exists_or_initialize(blocks[0]).register_hook(
            SpectrumQwenHeadBlockHook(state_manager), _SPECTRUM_QWEN_HEAD_BLOCK_HOOK
        )
        for block in blocks[1:-1]:
            HookRegistry.check_if_exists_or_initialize(block).register_hook(
                SpectrumQwenBlockHook(state_manager), _SPECTRUM_QWEN_BLOCK_HOOK
            )
        HookRegistry.check_if_exists_or_initialize(blocks[-1]).register_hook(
            SpectrumQwenBlockHook(state_manager, is_tail=True), _SPECTRUM_QWEN_BLOCK_HOOK
        )
        return

    # Z-Image Base and Turbo share the post-refiner block boundary.
    from ..models.transformers.transformer_z_image import ZImageTransformer2DModel

    if isinstance(unwrapped, ZImageTransformer2DModel):
        historical_base = (
            config.coordinate_policy == "runtime_horizon_normalized"
            and 20 <= config.num_inference_steps <= 40
            and config.forecast_step_indices is not None
        )
        experimental_base = (
            type(config.num_inference_steps) is int
            and 1 <= config.num_inference_steps <= 80
            and not 20 <= config.num_inference_steps <= 40
            and config in (
                SpectrumCacheConfig.for_zimage_base_variable(config.num_inference_steps),
                SpectrumCacheConfig.for_zimage_base_late50(config.num_inference_steps),
            )
        )
        base_profile = historical_base or experimental_base
        turbo_profile = config == SpectrumCacheConfig.for_zimage_turbo() or (
            type(config.num_inference_steps) is int
            and 1 <= config.num_inference_steps <= 80
            and config == SpectrumCacheConfig.for_zimage_turbo_variable(config.num_inference_steps)
        )
        if not (base_profile or turbo_profile):
            raise ValueError(
                "Z-Image SPECTRUM requires historical N20–40 Base, exact N1–80 research Base (including LATE50), "
                "or exact N1–80 research Turbo (including 8-step P3_356) profile."
            )
        expected = {
            "all_patch_size": (2,),
            "all_f_patch_size": (1,),
            "in_channels": 16,
            "dim": 3840,
            "n_layers": 30,
            "n_refiner_layers": 2,
            "n_heads": 30,
            "n_kv_heads": 30,
            "cap_feat_dim": 2560,
            "siglip_feat_dim": None,
        }
        observed = {
            name: tuple(getattr(unwrapped.config, name)) if name in {"all_patch_size", "all_f_patch_size"}
            else getattr(unwrapped.config, name, None)
            for name in expected
        }
        blocks = list(unwrapped.layers)
        if observed != expected or len(blocks) != 30:
            raise ValueError("Z-Image SPECTRUM requires the historical standard 30-block T2I architecture.")

        from .spectrum_zimage import SpectrumZImageBlockHook, SpectrumZImageDenoiserHook, SpectrumZImageState

        manager = StateManager(SpectrumZImageState, init_args=(config,))
        HookRegistry.check_if_exists_or_initialize(module).register_hook(
            SpectrumZImageDenoiserHook(manager), _SPECTRUM_DENOISER_HOOK
        )
        for index, block in enumerate(blocks):
            HookRegistry.check_if_exists_or_initialize(block).register_hook(
                SpectrumZImageBlockHook(manager, head=index == 0, tail=index == 29),
                _SPECTRUM_HEAD_BLOCK_HOOK if index == 0 else _SPECTRUM_BLOCK_HOOK,
            )
        return

    from ..models.transformers.transformer_lumina2 import Lumina2Transformer2DModel

    if isinstance(unwrapped, Lumina2Transformer2DModel):
        from .spectrum_cache_netayume import apply_spectrum_cache_netayume

        apply_spectrum_cache_netayume(module, config)
        return

    from ..models.transformers.auraflow_transformer_2d import AuraFlowTransformer2DModel

    if isinstance(unwrapped, AuraFlowTransformer2DModel):
        from .spectrum_cache_pony_v7 import apply_spectrum_cache_pony_v7

        apply_spectrum_cache_pony_v7(module, config)
        return

    raise ValueError(
        "SPECTRUM supports qualified FLUX.2 Klein Base, Neta Yume/Lumina2, Pony V7/AuraFlow, "
        "experimental Krea 2 Raw/Kroma Turbo OPD, bounded Qwen-Image, Z-Image Base/Turbo, FLUX.3 Base, Anima/Cosmos "
        "and SDXL/SD1.5 UNet only: "
        f"got {type(unwrapped).__name__}."
    )
