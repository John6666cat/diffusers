"""Opt-in request-scoped Spectrum caching for Klein Base 4B T2I."""
from contextlib import contextmanager

from diffusers.hooks.spectrum_cache import SpectrumCacheConfig


@contextmanager
def cache_session(
    transformer,
    num_inference_steps: int,
    *,
    mode: str = "off",
    in_domain: bool = False,
    history_ok: bool = True,
    benefit_ok: bool = True,
    manual_config: SpectrumCacheConfig | None = None,
):
    """Own one request's cache. Never replace a cache owned by another caller.

    `in_domain` attests to the supported model and solver, not image quality.
    The caller must use the same N and standard Euler grid.
    Manual keeps the supplied predictor and mask, including adaptive schedules.
    """
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError("num_inference_steps must be a positive integer")
    if mode not in ("off", "on", "manual"):
        raise ValueError("mode must be off, on, or manual")
    if transformer.is_cache_enabled:
        raise ValueError("The trial requires a cache-free transformer at entry")
    if mode == "manual":
        if not isinstance(manual_config, SpectrumCacheConfig):
            raise ValueError("manual mode requires SpectrumCacheConfig")
        if manual_config.num_inference_steps != num_inference_steps:
            raise ValueError("manual config N must match the request")
        config = manual_config
    else:
        if manual_config is not None:
            raise ValueError("manual_config is only accepted in manual mode")
        config = None
        if mode == "on" and 1 <= num_inference_steps <= 80:
            config = SpectrumCacheConfig.for_flux2_klein_base4b_stable_candidate(
                num_inference_steps, in_domain=in_domain, history_ok=history_ok, benefit_ok=benefit_ok
            )
    if config is not None and config.forecast_step_indices == ():
        config = None
    if config is None:
        yield None
        return

    transformer.enable_cache(config)
    try:
        yield config
    finally:
        transformer.disable_cache()


def _placement_v03(pipe, n, kwargs):
    """Preview the standard Klein T2I grid without mutating the request scheduler."""
    import numpy as np

    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
    from diffusers.hooks.spectrum_placement import KLEIN_BASE_4B
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    if type(n) is not int or n not in KLEIN_BASE_4B.steps or type(pipe) is not Flux2KleinPipeline:
        return None
    if pipe.config.is_distilled or type(pipe.scheduler) is not FlowMatchEulerDiscreteScheduler:
        return None
    cfg = pipe.scheduler.config
    if (not cfg.use_dynamic_shifting or cfg.time_shift_type != "exponential" or cfg.num_train_timesteps != 1000
            or cfg.shift_terminal or cfg.invert_sigmas or cfg.use_karras_sigmas or cfg.use_exponential_sigmas
            or cfg.use_beta_sigmas or cfg.get("use_flow_sigmas", False) or cfg.get("stochastic_sampling", False)):
        return None
    # Only the calibrated 32 x 32 packed image grid and guidance are admitted.
    side = 32 * 2 * pipe.vae_scale_factor
    if kwargs.get("height") != side or kwargs.get("width") != side or kwargs.get("guidance_scale", 4.0) != 4.0:
        return None
    latents = kwargs.get("latents")
    if latents is not None and (latents.ndim != 4 or tuple(latents.shape[-2:]) != (32, 32)):
        return None
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(cfg)
    scheduler.set_timesteps(n, sigmas=np.linspace(1.0, 1 / n, n), mu=compute_empirical_mu(32 * 32, n))
    return SpectrumCacheConfig.for_flux2_klein_base4b_placement_v03(scheduler.sigmas, in_domain=True)


def generate(
    pipe,
    prompt: str | list[str] | None = None,
    *,
    num_inference_steps: int,
    mode: str = "off",
    in_domain: bool = False,
    history_ok: bool = True,
    benefit_ok: bool = True,
    manual_config: SpectrumCacheConfig | None = None,
    **kwargs,
):
    """Bind the plan to one actual pipeline request (no pipeline monkeypatch).

    The caller confirms the Klein Base 4B model and standard FlowMatch Euler
    schedule via `in_domain`. Static inputs, batch size, geometry and CFG are
    passed through to the pipeline. Reference images, custom sigma grids and
    arbitrary callbacks are outside the automatic T2I schedule contract.
    Use mode="v03" for the experimental grid-derived profile (explicit height
    and width, 512 square on Base 4B, CFG 4, N50/80). Mode "on" keeps v0.2.
    Manual keeps the explicit config and remains the caller's responsibility.
    """
    supported_request = all(kwargs.get(key) is None for key in ("image", "sigmas", "callback_on_step_end"))
    if mode == "v03":
        if manual_config is not None:
            raise ValueError("manual_config is only accepted in manual mode")
        eligible = in_domain and supported_request and history_ok and benefit_ok
        manual_config = _placement_v03(pipe, num_inference_steps, kwargs) if eligible else None
        mode = "manual" if manual_config is not None else "off"
    with cache_session(
        pipe.transformer, num_inference_steps, mode=mode,
        in_domain=in_domain and supported_request, history_ok=history_ok,
        benefit_ok=benefit_ok, manual_config=manual_config,
    ):
        return pipe(prompt=prompt, num_inference_steps=num_inference_steps, **kwargs)
