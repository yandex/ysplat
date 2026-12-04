# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

import gsplat
from gsplat.cuda._lidar import (
    RowOffsetStructuredSpinningLidarModelParameters,
    SpinningDirection,
    compute_angles_to_columns_map,
    compute_tiling,
    sensor_angles_to_rays,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(not gsplat.has_3dgut(), reason="3DGUT support isn't built in")
@pytest.mark.parametrize(
    ("batch_size", "num_cameras"),
    [(1, 1), (2, 2)],
    ids=["single_image", "batched_images"],
)
@torch.no_grad()
def test_lidar_phase_flatten_ids(batch_size, num_cameras):
    device = torch.device("cuda")
    num_rows = 16
    lidar_params = RowOffsetStructuredSpinningLidarModelParameters(
        row_elevations_rad=torch.linspace(0.2, -0.2, num_rows, device=device),
        column_azimuths_rad=torch.linspace(
            math.pi - 0.005, -math.pi + 0.005, 360, device=device
        ),
        row_azimuth_offsets_rad=torch.linspace(-0.01, 0.01, num_rows, device=device),
        spinning_direction=SpinningDirection.CLOCKWISE,
        spinning_frequency_hz=10.0,
    )
    lidar = gsplat.RowOffsetStructuredSpinningLidarModelParametersExt(
        lidar_params,
        compute_angles_to_columns_map(lidar_params),
        compute_tiling(
            lidar_params,
            n_bins_elevation=4,
            max_pts_per_tile=32,
            resolution_elevation=200,
            densification_factor_azimuth=2,
        ),
    )
    means = torch.tensor(
        [[-10.0, -0.25, 0.0], [8.0, 0.5, 0.0], [12.0, -2.0, 0.1]],
        device=device,
    ).expand(batch_size, -1, -1)
    velocities = means.new_tensor(
        [[0.0, -4.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    ).expand_as(means)
    num_gaussians = means.shape[-2]
    num_images = batch_size * num_cameras
    viewmats = torch.eye(4, device=device).expand(batch_size, num_cameras, 4, 4)
    ray_angles = lidar_params.elements_to_sensor_angles(lidar_params.create_elements())
    directions = sensor_angles_to_rays(lidar_params, ray_angles).sensor_rays.reshape(
        lidar.n_rows, lidar.n_columns, 3
    )
    rays = torch.cat((torch.zeros_like(directions), directions), dim=-1)
    rays_time = torch.linspace(0.0, 1.0, lidar.n_columns, device=device)
    _, alphas, meta = gsplat.rasterization(
        means=means,
        quats=means.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(
            batch_size, num_gaussians, 4
        ),
        scales=torch.full_like(means, 0.12),
        opacities=means.new_full((batch_size, num_gaussians), 0.8),
        colors=None,
        viewmats=viewmats,
        Ks=torch.eye(3, device=device).expand(batch_size, num_cameras, 3, 3),
        width=lidar.n_columns,
        height=lidar.n_rows,
        render_mode="Ed",
        camera_model="lidar",
        lidar_coeffs=lidar,
        with_ut=True,
        with_eval3d=True,
        packed=False,
        global_z_order=False,
        rolling_shutter=gsplat.RollingShutterType.ROLLING_LEFT_TO_RIGHT,
        viewmats_rs=viewmats,
        velocities=velocities,
        rays=rays.expand(batch_size, num_cameras, -1, -1, -1),
        rays_time=rays_time.expand(batch_size, num_cameras, lidar.n_rows, -1),
        lidar_phase_modeling=True,
    )

    assert (alphas.flatten(2).amax(dim=-1) > 0).all()
    assert meta["flatten_ids"].dtype == torch.int32
    flatten_ids = meta["flatten_ids"].long()
    image_offsets = meta["isect_offsets"][..., 0, 0].flatten().long()
    image_counts = image_offsets.diff(
        append=image_offsets.new_tensor([flatten_ids.numel()])
    )
    expected_image_ids = torch.arange(num_images, device=device).repeat_interleave(
        image_counts
    )
    torch.testing.assert_close(flatten_ids // num_gaussians, expected_image_ids)
    torch.testing.assert_close(
        flatten_ids.bincount(minlength=num_images * num_gaussians),
        meta["tiles_per_gauss"].flatten().long(),
    )
    first_gaussian_depth_keys = meta["isect_ids"][flatten_ids == 0] & ((1 << 32) - 1)
    assert first_gaussian_depth_keys.unique().numel() == 2
