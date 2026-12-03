# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

import gsplat
from gsplat.cuda._wrapper import (
    fully_fused_projection_with_ut,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels_eval3d_extra,
)
from gsplat.rendering import (
    RendererConfig_MixedBatch,
    RendererConfig_ParallelBatch,
    rasterization,
    render_mode_has_color,
)


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device"),
    pytest.mark.skipif(not gsplat.has_3dgut(), reason="3DGUT support is not built"),
]


def _scene(*, requires_grad: bool):
    device = torch.device("cuda")
    height = width = 16
    means = torch.tensor(
        [[0.0, 0.0, 2.0], [0.0, 0.0, 3.0]],
        device=device,
        requires_grad=requires_grad,
    )
    quats = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0]] * 2,
        device=device,
        requires_grad=requires_grad,
    )
    scales = torch.ones((2, 3), device=device, requires_grad=requires_grad)
    opacities = torch.full((2,), 0.5, device=device, requires_grad=requires_grad)
    colors = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        device=device,
        requires_grad=requires_grad,
    )
    viewmats = torch.eye(4, device=device).unsqueeze(0)
    Ks = torch.tensor(
        [[[8.0, 0.0, 8.0], [0.0, 8.0, 8.0], [0.0, 0.0, 1.0]]],
        device=device,
    )
    rays = torch.zeros((1, height, width, 6), device=device)
    rays[..., 5] = 1.0
    rays.requires_grad_(requires_grad)
    return means, quats, scales, opacities, colors, viewmats, Ks, rays


def _render(*, requires_grad: bool, with_eval3d: bool = True):
    scene = _scene(requires_grad=requires_grad)
    render, alpha, meta = rasterization(
        *scene[:7],
        16,
        16,
        packed=False,
        tile_size=16,
        with_ut=True,
        with_eval3d=with_eval3d,
        rays=scene[7],
        return_depth_dispersion=True,
        # Exercise the parallel traversal for depth-moment outputs.
        renderer_config=RendererConfig_ParallelBatch(),
    )
    return render, alpha, meta, scene[:5] + (scene[7],)


def test_squared_depth_dispersion_matches_pairwise_expectation_and_keeps_mass_separate():
    render, alpha, meta, _ = _render(requires_grad=False)

    raw = meta["depth_squared_dispersion"]
    log = meta["log_depth_squared_dispersion"]
    raw_unnormalized = meta["depth_squared_dispersion_unnormalized"]
    log_unnormalized = meta["log_depth_squared_dispersion_unnormalized"]
    moments = meta["depth_linear_moments"]
    assert raw.shape == (1, 16, 16)
    assert log.shape == raw.shape
    assert moments.shape == (1, 16, 16, 4)
    assert not raw.requires_grad
    assert not log.requires_grad

    # Alpha compositing gives weights (0.5, 0.25), total mass W=0.75.
    # Both outputs are E[(X-X')**2], with the compositing mass normalized by W**2.
    expected_raw = 2.0 * 0.5 * 0.25 * (3.0 - 2.0) ** 2 / 0.75**2
    expected_log = 2.0 * 0.5 * 0.25 * (math.log(3.0) - math.log(2.0)) ** 2 / 0.75**2
    expected_moments = torch.tensor(
        [
            0.5 * 2.0 + 0.25 * 3.0,
            0.5 * 2.0**2 + 0.25 * 3.0**2,
            0.5 * math.log(2.0) + 0.25 * math.log(3.0),
            0.5 * math.log(2.0) ** 2 + 0.25 * math.log(3.0) ** 2,
        ],
        device="cuda",
    )
    torch.testing.assert_close(alpha[0, 8, 8, 0], torch.tensor(0.75, device="cuda"))
    torch.testing.assert_close(raw[0, 8, 8], torch.tensor(expected_raw, device="cuda"))
    torch.testing.assert_close(log[0, 8, 8], torch.tensor(expected_log, device="cuda"))
    torch.testing.assert_close(
        raw_unnormalized[0, 8, 8], torch.tensor(expected_raw * 0.75**2, device="cuda")
    )
    torch.testing.assert_close(
        log_unnormalized[0, 8, 8], torch.tensor(expected_log * 0.75**2, device="cuda")
    )
    torch.testing.assert_close(moments[0, 8, 8], expected_moments)
    assert torch.isfinite(render).all()


def test_squared_depth_dispersion_accepts_descending_hit_distance_order():
    from gsplat.cuda._wrapper import (
        fully_fused_projection_with_ut,
        isect_offset_encode,
        isect_tiles,
        rasterize_to_pixels_eval3d_extra,
    )

    scene = _scene(requires_grad=False)
    means, quats, scales, opacities, colors, viewmats, Ks, rays = scene
    opacities = torch.tensor([0.8, 0.2], device="cuda")
    radii, means2d, depths, _, _ = fully_fused_projection_with_ut(
        means, quats, scales, opacities, viewmats, Ks, 16, 16
    )
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, 16, 1, 1)
    isect_offsets = isect_offset_encode(isect_ids, 1, 1, 1)

    # The regular intersection order is near-to-far. Reverse the only tile's
    # list so accumulation sees hit distances 3 then 2.
    assert flatten_ids.numel() == 2
    outputs = rasterize_to_pixels_eval3d_extra(
        means,
        quats,
        scales,
        colors.unsqueeze(0),
        opacities.unsqueeze(0),
        viewmats,
        Ks,
        16,
        16,
        16,
        isect_offsets,
        flatten_ids.flip(0),
        rays=rays.reshape(1, -1, 6),
        return_depth_dispersion=True,
        renderer_config=RendererConfig_ParallelBatch(),
    )
    moments = outputs[-1]

    # Reversed traversal gives compositing weights 0.2 at depth 3 and
    # (1-0.2)*0.8 = 0.64 at depth 2, with W=0.84.
    expected_moments = torch.tensor(
        [
            0.2 * 3.0 + 0.64 * 2.0,
            0.2 * 3.0**2 + 0.64 * 2.0**2,
            0.2 * math.log(3.0) + 0.64 * math.log(2.0),
            0.2 * math.log(3.0) ** 2 + 0.64 * math.log(2.0) ** 2,
        ],
        device="cuda",
    )
    torch.testing.assert_close(
        outputs[1][0, 8, 8, 0], torch.tensor(0.84, device="cuda")
    )
    torch.testing.assert_close(
        moments[0, 8, 8],
        expected_moments,
    )


def test_depth_dispersion_and_linear_moments_support_backward():
    render, alpha, meta, parameters = _render(requires_grad=True)
    differentiable_outputs = (
        meta["depth_linear_moments"],
        meta["depth_squared_dispersion_unnormalized"],
        meta["depth_squared_dispersion"],
        meta["log_depth_squared_dispersion_unnormalized"],
        meta["log_depth_squared_dispersion"],
    )
    assert all(output.requires_grad for output in differentiable_outputs)

    # At the center ray the Gaussian response is maximal, so compositing uses
    # w = [a0, (1-a0)*a1] and hit distances equal the two z coordinates. Build
    # the same closure in ordinary PyTorch as a gradient reference.
    reference_depths = torch.tensor([2.0, 3.0], device="cuda", requires_grad=True)
    reference_opacities = torch.full((2,), 0.5, device="cuda", requires_grad=True)
    reference_weights = torch.stack(
        [
            reference_opacities[0],
            (1.0 - reference_opacities[0]) * reference_opacities[1],
        ]
    )
    reference_weight_sum = reference_weights.sum()
    reference_log_depths = reference_depths.log()
    reference_moments = torch.stack(
        [
            (reference_weights * reference_depths).sum(),
            (reference_weights * reference_depths.square()).sum(),
            (reference_weights * reference_log_depths).sum(),
            (reference_weights * reference_log_depths.square()).sum(),
        ]
    )
    reference_depth_unnormalized = 2.0 * (
        reference_weight_sum * reference_moments[1] - reference_moments[0].square()
    )
    reference_log_unnormalized = 2.0 * (
        reference_weight_sum * reference_moments[3] - reference_moments[2].square()
    )
    reference_loss = (
        reference_moments.sum()
        + reference_depth_unnormalized
        + reference_depth_unnormalized / reference_weight_sum.square()
        + reference_log_unnormalized
        + reference_log_unnormalized / reference_weight_sum.square()
    )
    reference_loss.backward()

    loss = sum(output[0, 8, 8].sum() for output in differentiable_outputs)
    loss.backward()
    for parameter in parameters:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert parameters[0].grad[:, 2].abs().sum() > 0
    assert parameters[3].grad.abs().sum() > 0
    assert parameters[-1].grad.abs().sum() > 0
    torch.testing.assert_close(
        parameters[0].grad[:, 2], reference_depths.grad, rtol=2e-4, atol=2e-4
    )
    torch.testing.assert_close(
        parameters[3].grad, reference_opacities.grad, rtol=2e-4, atol=2e-4
    )


def test_linear_moment_backward_matches_reference_across_batch_boundary():
    # tile_size=16 makes one logical raster batch 256 Gaussians. Two extra
    # samples exercise the persisted moment prefix used by the shared
    # batch-parallel backward kernel.
    sample_count = 258
    device = torch.device("cuda")
    depths = torch.linspace(2.0, 4.0, sample_count, device=device)
    means = torch.zeros((sample_count, 3), device=device)
    means[:, 2] = depths
    means.requires_grad_()
    opacities = torch.full((sample_count,), 5.0e-3, device=device, requires_grad=True)
    quats = torch.zeros((sample_count, 4), device=device)
    quats[:, 0] = 1.0
    scales = torch.ones((sample_count, 3), device=device)
    colors = torch.ones((sample_count, 3), device=device)
    viewmats = torch.eye(4, device=device).unsqueeze(0)
    Ks = torch.tensor(
        [[[8.0, 0.0, 8.0], [0.0, 8.0, 8.0], [0.0, 0.0, 1.0]]],
        device=device,
    )
    rays = torch.zeros((1, 16, 16, 6), device=device)
    rays[..., 5] = 1.0

    _, _, meta = rasterization(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        16,
        16,
        packed=False,
        tile_size=16,
        with_ut=True,
        with_eval3d=True,
        rays=rays,
        return_depth_dispersion=True,
        renderer_config=RendererConfig_ParallelBatch(),
    )
    meta["depth_linear_moments"][0, 8, 8].sum().backward()

    reference_depths = depths.detach().clone().requires_grad_()
    reference_opacities = opacities.detach().clone().requires_grad_()
    transmittance = torch.cumprod(
        torch.cat(
            [
                torch.ones((1,), device=device),
                1.0 - reference_opacities[:-1],
            ]
        ),
        dim=0,
    )
    weights = transmittance * reference_opacities
    log_depths = reference_depths.log()
    reference_moments = torch.stack(
        [
            (weights * reference_depths).sum(),
            (weights * reference_depths.square()).sum(),
            (weights * log_depths).sum(),
            (weights * log_depths.square()).sum(),
        ]
    )
    reference_moments.sum().backward()

    torch.testing.assert_close(
        means.grad[:, 2], reference_depths.grad, rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(
        opacities.grad, reference_opacities.grad, rtol=1e-3, atol=1e-3
    )


def test_depth_dispersion_requires_eval3d():
    with pytest.raises(
        ValueError,
        match="return_depth_dispersion=True requires with_eval3d=True",
    ):
        _render(requires_grad=False, with_eval3d=False)


@pytest.mark.parametrize("count", [0, 2, 257, 1025])
@pytest.mark.parametrize("tile_size", [8, 16])
@torch.inference_mode()
def test_parallel_moments_match_mixed_across_batches(count, tile_size):
    device = torch.device("cuda")
    empty = count == 0
    count = max(1, count)
    means = torch.zeros((count, 3), device=device)
    means[:, 2] = torch.linspace(4.0, 6.0, count, device=device)
    quats = torch.zeros((count, 4), device=device)
    quats[:, 0] = 1.0
    opacities = torch.full((count,), 0.02, device=device)
    if empty:
        opacities.zero_()
    else:
        means[-1, 2] = 300.0
        opacities[-1] = 0.99
    kwargs = dict(
        means=means,
        quats=quats,
        scales=torch.full_like(means, 0.5),
        opacities=opacities,
        colors=None,
        viewmats=torch.eye(4, device=device)[None],
        Ks=torch.tensor(
            [[[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]], device=device
        ),
        width=1,
        height=1,
        tile_size=tile_size,
        packed=False,
        with_ut=True,
        with_eval3d=True,
        eps2d=0.0,
        render_mode="Ed",
        return_depth_dispersion=True,
    )
    expected, expected_alpha, expected_meta = rasterization(
        **kwargs, renderer_config=RendererConfig_MixedBatch()
    )
    actual, actual_alpha, actual_meta = rasterization(
        **kwargs, renderer_config=RendererConfig_ParallelBatch()
    )
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(actual_alpha, expected_alpha, atol=2e-5, rtol=2e-5)
    for name in (
        "depth_linear_moments",
        "depth_squared_dispersion",
        "depth_squared_dispersion_unnormalized",
        "log_depth_squared_dispersion",
        "log_depth_squared_dispersion_unnormalized",
    ):
        torch.testing.assert_close(
            actual_meta[name], expected_meta[name], atol=2e-3, rtol=2e-5
        )


def test_depth_dispersion_uses_parallel_forward():
    _render(requires_grad=False)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        _render(requires_grad=False)
        torch.cuda.synchronize()
    assert any("fwd_partials_kernel" in event.name for event in prof.events())


def test_parallel_moment_sample_counts():
    _, _, meta, _ = _render(requires_grad=False)
    counts = meta["depth_moment_sample_counts"]
    assert counts.dtype == torch.int32
    assert counts.shape == (1, 16, 16)
    assert counts[0, 8, 8].item() == 2


@pytest.mark.parametrize(
    "renderer", [RendererConfig_MixedBatch, RendererConfig_ParallelBatch]
)
@torch.inference_mode()
def test_zero_explicit_direction_is_inactive(renderer):
    scene = _scene(requires_grad=False)
    kwargs = dict(
        packed=False,
        tile_size=16,
        with_ut=True,
        with_eval3d=True,
        return_depth_dispersion=True,
        renderer_config=renderer(),
    )
    reference, ref_alpha, ref_meta = rasterization(
        *scene[:7], 16, 16, rays=scene[7], **kwargs
    )
    rays = scene[7].clone()
    rays[0, 0, 0, 3:] = 0
    actual, alpha, meta = rasterization(*scene[:7], 16, 16, rays=rays, **kwargs)
    assert alpha[0, 0, 0, 0].item() == 0
    assert actual[0, 0, 0].count_nonzero() == 0
    assert meta["depth_linear_moments"][0, 0, 0].count_nonzero() == 0
    active = torch.ones((1, 16, 16), dtype=torch.bool, device="cuda")
    active[0, 0, 0] = False
    torch.testing.assert_close(actual[active], reference[active], atol=0, rtol=0)
    torch.testing.assert_close(alpha[active], ref_alpha[active], atol=0, rtol=0)
    torch.testing.assert_close(
        meta["depth_linear_moments"][active],
        ref_meta["depth_linear_moments"][active],
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize(
    "renderer", [RendererConfig_MixedBatch, RendererConfig_ParallelBatch]
)
def test_inactive_explicit_ray_has_zero_gradients(renderer):
    scene = _scene(requires_grad=True)
    with torch.no_grad():
        scene[7][0, 0, 0, 3:] = 0
    render, alpha, meta = rasterization(
        *scene[:7],
        16,
        16,
        rays=scene[7],
        packed=False,
        tile_size=16,
        with_ut=True,
        with_eval3d=True,
        return_depth_dispersion=True,
        renderer_config=renderer(),
    )
    loss = (
        render[0, 0, 0].sum()
        + alpha[0, 0, 0].sum()
        + meta["depth_linear_moments"][0, 0, 0].sum()
    )
    loss.backward()
    for parameter in scene[:5] + (scene[7],):
        assert parameter.grad is not None
        assert parameter.grad.count_nonzero() == 0


@pytest.mark.parametrize("render_mode", ["RGB+ED", "RGB+D", "ED", "D"])
@pytest.mark.parametrize("channel_chunk", [1, 4])
@torch.inference_mode()
def test_parallel_depth_preserves_cross_batch_cutoff(render_mode, channel_chunk):
    # The first batch leaves T above the cutoff. The far Gaussian in the
    # next batch crosses it and must not contribute to any output channel.
    device = torch.device("cuda")
    count = 257
    means = torch.zeros((count, 3), device=device)
    means[:, 2] = 5.0
    means[-1, 2] = 300.0
    quats = torch.zeros((count, 4), device=device)
    quats[:, 0] = 1.0
    opacities = torch.full((count,), 0.02, device=device)
    opacities[-1] = 0.99
    colors = torch.full((count, 3), 0.2, device=device)
    colors[-1] = 0.8
    signals = torch.ones((count, 2), device=device)
    signals[-1] = 3.0
    kwargs = dict(
        means=means,
        quats=quats,
        scales=torch.full_like(means, 0.5),
        opacities=opacities,
        colors=colors if render_mode_has_color(render_mode) else None,
        extra_signals=signals,
        viewmats=torch.eye(4, device=device)[None],
        Ks=torch.tensor(
            [[[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]], device=device
        ),
        width=1,
        height=1,
        tile_size=16,
        channel_chunk=channel_chunk,
        eps2d=0.0,
        packed=False,
        with_ut=True,
        with_eval3d=True,
        render_mode=render_mode,
    )
    reference, alpha, reference_meta = gsplat.rasterization(
        **kwargs, renderer_config=RendererConfig_MixedBatch()
    )
    actual, actual_alpha, actual_meta = gsplat.rasterization(
        **kwargs, renderer_config=RendererConfig_ParallelBatch()
    )
    depth_channel = 3 if render_mode_has_color(render_mode) else 0
    expected_depth = torch.full_like(reference[..., depth_channel], 5.0)
    if render_mode in ("RGB+D", "D"):
        expected_depth *= alpha[..., 0]
    torch.testing.assert_close(reference[..., depth_channel], expected_depth)
    assert alpha.item() < 0.999
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual_alpha, alpha, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        actual_meta["render_extra_signals"],
        reference_meta["render_extra_signals"],
        atol=2e-5,
        rtol=2e-5,
    )


def _parallel_moment_scene(
    n=769, opacity=0.005, gradients=True, normals=False, size=(16, 16)
):
    torch.manual_seed(42)
    height, width = size
    means = torch.zeros(n, 3, device="cuda")
    means[:, 2] = torch.linspace(2.0, 6.0, n, device="cuda")
    quats = torch.zeros(n, 4, device="cuda")
    quats[:, 0] = 1.0
    scales = torch.ones(n, 3, device="cuda") * 2.0
    colors = torch.rand(n, 3, device="cuda")
    opacities = torch.full((n,), opacity, device="cuda")
    rays = torch.zeros(1, height, width, 6, device="cuda")
    rays[..., 5] = 1.0
    params = dict(
        means=means,
        quats=quats,
        scales=scales,
        colors=colors,
        opacities=opacities,
        rays=rays,
    )
    for value in params.values():
        value.requires_grad_(gradients)
    return dict(
        **params,
        viewmats=torch.eye(4, device="cuda")[None],
        Ks=torch.tensor(
            [[[8.0, 0.0, 8.0], [0.0, 8.0, 8.0], [0.0, 0.0, 1.0]]], device="cuda"
        ),
        width=width,
        height=height,
        packed=False,
        tile_size=16,
        with_ut=True,
        with_eval3d=True,
        return_depth_dispersion=True,
        return_normals=normals,
    )


def _render_parallel_moments(config, parallel):
    return rasterization(
        **config,
        renderer_config=(
            RendererConfig_ParallelBatch() if parallel else RendererConfig_MixedBatch()
        ),
    )


@pytest.mark.parametrize("gradients", [False, True])
def test_moment_request_executes_parallel_cuda_forward(gradients):
    config = _parallel_moment_scene(gradients=gradients)
    _render_parallel_moments(config, True)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        _render_parallel_moments(config, True)
        torch.cuda.synchronize()
    kernels = [
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert any("fwd_partials_kernel" in name for name in kernels), kernels
    assert not any("serial_batch_fwd_kernel" in name for name in kernels), kernels


def _moment_output_items(result):
    image, alpha, meta = result
    values = dict(image=image, alpha=alpha)
    for key in (
        "normals",
        "depth_linear_moments",
        "depth_squared_dispersion",
        "log_depth_squared_dispersion",
        "depth_squared_dispersion_unnormalized",
        "log_depth_squared_dispersion_unnormalized",
    ):
        if key in meta:
            values[key] = meta[key]
    return values


@pytest.mark.parametrize("opacity", [0.005, 0.02, 0.1])
@pytest.mark.parametrize("gradients", [False, True])
@pytest.mark.parametrize("normals", [False, True])
def test_moments_and_distortion_match_serial_across_batch_boundaries(
    opacity, gradients, normals
):
    config = _parallel_moment_scene(
        opacity=opacity, gradients=gradients, normals=normals, size=(17, 19)
    )
    serial = _moment_output_items(_render_parallel_moments(config, False))
    parallel = _moment_output_items(_render_parallel_moments(config, True))
    for key in serial:
        torch.testing.assert_close(
            parallel[key],
            serial[key],
            rtol=1e-5,
            atol=2e-5,
            msg=lambda msg: key + ": " + msg,
        )


@pytest.mark.parametrize("opacity", [0.005, 0.02, 0.1])
def test_moment_and_distortion_geometry_gradients_match_serial(opacity):
    config = _parallel_moment_scene(opacity=opacity, normals=True)
    grads = []
    for parallel in (False, True):
        for value in config.values():
            if torch.is_tensor(value):
                value.grad = None
        values = _moment_output_items(_render_parallel_moments(config, parallel))
        loss = sum(
            (
                value
                * torch.linspace(0.2, 0.9, value.numel(), device="cuda").reshape_as(
                    value
                )
            ).mean()
            for value in values.values()
        )
        loss.backward()
        grads.append(
            {
                key: value.grad.clone()
                for key, value in config.items()
                if torch.is_tensor(value) and value.grad is not None
            }
        )
    for key in grads[0]:
        torch.testing.assert_close(
            grads[1][key],
            grads[0][key],
            rtol=2e-5,
            atol=2e-5,
            msg=lambda msg: key + ": " + msg,
        )


@pytest.mark.parametrize("empty", [False, True])
def test_moments_are_zero_for_empty_and_masked_tiles(empty):
    config = _parallel_moment_scene(n=2, gradients=True, size=(16, 32))
    radii, means2d, depths, _, _ = fully_fused_projection_with_ut(
        config["means"],
        config["quats"],
        config["scales"],
        config["opacities"],
        config["viewmats"],
        config["Ks"],
        32,
        16,
    )
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, 16, 2, 1)
    offsets = isect_offset_encode(isect_ids, 1, 2, 1)
    if empty:
        offsets = torch.zeros_like(offsets)
        flatten_ids = flatten_ids[:0]
    mask = torch.tensor([[[True, False]]], device="cuda")
    results = []
    for parallel in (False, True):
        results.append(
            rasterize_to_pixels_eval3d_extra(
                config["means"],
                config["quats"],
                config["scales"],
                config["colors"][None],
                config["opacities"][None],
                config["viewmats"],
                config["Ks"],
                32,
                16,
                16,
                offsets,
                flatten_ids,
                rays=config["rays"].reshape(1, -1, 6),
                masks=mask,
                return_depth_dispersion=True,
                return_sample_counts=True,
                return_normals=True,
                renderer_config=RendererConfig_ParallelBatch()
                if parallel
                else RendererConfig_MixedBatch(),
            )
        )
    for serial, parallel in zip(*results):
        if serial is not None:
            torch.testing.assert_close(parallel, serial)
    assert torch.count_nonzero(results[1][-1][..., 16:, :]) == 0
    if empty:
        assert torch.count_nonzero(results[1][-1]) == 0


@pytest.mark.parametrize("tile_size", [8, 16])
@pytest.mark.parametrize("opacity", [0.005, 0.02])
def test_moment_state_handles_multiple_images_and_pixel_stripes(tile_size, opacity):
    config = _parallel_moment_scene(opacity=opacity, normals=True, size=(17, 19))
    for key in ("means", "quats", "scales", "colors", "opacities"):
        value = config[key].detach()
        config[key] = value[None].repeat(2, *([1] * value.ndim)).requires_grad_(True)
    config["viewmats"] = config["viewmats"][None].repeat(2, 2, 1, 1)
    config["Ks"] = config["Ks"][None].repeat(2, 2, 1, 1)
    rays = config["rays"].detach()[None].repeat(2, 2, 1, 1, 1)
    rays[1, 1, ..., 3] = 0.1
    config["rays"] = rays.requires_grad_(True)
    config["tile_size"] = tile_size
    serial = _moment_output_items(_render_parallel_moments(config, False))
    parallel = _moment_output_items(_render_parallel_moments(config, True))
    for key in serial:
        if "dispersion" in key:
            # A variance subtracts close uncentered moments. Its absolute
            # float32 error scales with those terms, not with the variance.
            index = 2 if key.startswith("log_") else 0
            moments = serial["depth_linear_moments"]
            weight = serial["alpha"].squeeze(-1)
            scale = 2 * (
                weight * moments[..., index + 1].abs() + moments[..., index].square()
            )
            if not key.endswith("unnormalized"):
                scale = scale / weight.square().clamp_min(1e-30)
            budget = 16 * torch.finfo(torch.float32).eps * scale + 1e-6
            assert torch.all((parallel[key] - serial[key]).abs() <= budget), key
        else:
            torch.testing.assert_close(
                parallel[key],
                serial[key],
                rtol=1e-5,
                atol=2e-5,
                msg=lambda msg: key + ": " + msg,
            )
