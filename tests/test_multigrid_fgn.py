"""Tests for the multi-grid FGN model."""

import numpy as np
import pytest
import torch

from graph_weather.models.fgn.multigrid_model import MultiGridFGN


def test_multigrid_fgn_forward_and_backward():
    """Test predictions, output shapes, and gradient propagation across grids."""
    lon_a = np.arange(0, 360, 30)
    lat_a = np.arange(-90, 91, 30)

    lon_b = np.arange(0, 360, 20)
    lat_b = np.arange(-90, 91, 30)

    model = MultiGridFGN(
        grid_lons=[lon_a, lon_b],
        grid_lats=[lat_a, lat_b],
        input_features_dims=[3, 3],
        output_features_dims=[2, 4],
        noise_dimension=4,
        hidden_dims=[8, 16],
        num_blocks=2,
        num_heads=2,
        splits=0,
        num_hops=1,
    )

    input_a = torch.randn(2, len(lon_a), len(lat_a), 3)
    input_b = torch.randn(2, len(lon_b), len(lat_b), 3)

    outputs = model([input_a, input_b], num_ensemble=2)

    assert len(outputs) == 2
    assert outputs[0].shape == (2, 2, len(lon_a), len(lat_a), 2)
    assert outputs[1].shape == (2, 2, len(lon_b), len(lat_b), 4)

    assert all(torch.isfinite(output).all() for output in outputs)

    loss = sum(output.square().mean() for output in outputs)
    loss.backward()

    assert any(p.grad is not None for p in model.encoders[0].parameters())
    assert any(p.grad is not None for p in model.encoders[1].parameters())
    assert any(p.grad is not None for p in model.processor.parameters())


def test_multigrid_fgn_requires_multiple_grids():
    """Reject configurations containing only one grid."""
    lon = np.arange(0, 360, 30)
    lat = np.arange(-90, 91, 30)

    try:
        MultiGridFGN(
            grid_lons=[lon],
            grid_lats=[lat],
            input_features_dims=[3],
            output_features_dims=[2],
            noise_dimension=4,
            hidden_dims=[8, 16],
            num_heads=2,
        )
    except ValueError as exc:
        assert "at least two grids" in str(exc)
    else:
        raise AssertionError("Expected ValueError for a single grid")


def test_multigrid_fgn_shares_information_between_grids():
    """Verify that one grid can influence another through the shared mesh."""
    lon_a = np.arange(0, 360, 30)
    lat_a = np.arange(-90, 91, 30)
    lon_b = np.arange(0, 360, 20)
    lat_b = np.arange(-90, 91, 30)

    torch.manual_seed(42)
    model = MultiGridFGN(
        grid_lons=[lon_a, lon_b],
        grid_lats=[lat_a, lat_b],
        input_features_dims=[3, 3],
        output_features_dims=[2, 4],
        noise_dimension=4,
        hidden_dims=[8, 16],
        num_blocks=2,
        num_heads=2,
        splits=0,
        num_hops=1,
    )
    model.eval()

    input_a = torch.randn(1, len(lon_a), len(lat_a), 3)
    input_b = torch.randn(1, len(lon_b), len(lat_b), 3)

    torch.manual_seed(123)
    output_a = model([input_a, input_b], num_ensemble=1)[0]

    torch.manual_seed(123)
    changed_output_a = model(
        [input_a, input_b + 1.0],
        num_ensemble=1,
    )[0]

    assert not torch.allclose(output_a, changed_output_a)


def test_multigrid_fgn_independent_output_grid():
    """Test forecasting on a grid that is not an input grid."""
    lon_a = np.arange(0, 360, 30)
    lat_a = np.arange(-90, 91, 30)

    lon_b = np.arange(0, 360, 20)
    lat_b = np.arange(-90, 91, 30)

    lon_c = np.arange(0, 360, 40)
    lat_c = np.arange(-90, 91, 45)

    model = MultiGridFGN(
        grid_lons=[lon_a, lon_b],
        grid_lats=[lat_a, lat_b],
        input_features_dims=[3, 3],
        output_features_dims=[4],
        noise_dimension=4,
        hidden_dims=[8, 16],
        num_blocks=2,
        num_heads=2,
        splits=0,
        num_hops=1,
        output_grid_lons=[lon_c],
        output_grid_lats=[lat_c],
    )

    input_a = torch.randn(2, len(lon_a), len(lat_a), 3)
    input_b = torch.randn(2, len(lon_b), len(lat_b), 3)

    outputs = model([input_a, input_b], num_ensemble=2)

    assert len(outputs) == 1
    assert outputs[0].shape == (2, 2, len(lon_c), len(lat_c), 4)
    assert torch.isfinite(outputs[0]).all()

    loss = outputs[0].square().mean()
    loss.backward()

    for module in [
        model.encoders[0],
        model.encoders[1],
        model.processor,
        model.output_grid_embedders[0],
        model.decoders[0],
    ]:
        gradients = [param.grad for param in module.parameters() if param.grad is not None]

        assert gradients
        assert all(torch.isfinite(grad).all() for grad in gradients)
        assert any(torch.count_nonzero(grad) > 0 for grad in gradients)


def test_multigrid_fgn_multiple_independent_outputs():
    """Test multiple independent output resolutions."""
    lon_a = np.arange(0, 360, 30)
    lat_a = np.arange(-90, 91, 30)

    lon_b = np.arange(0, 360, 20)
    lat_b = np.arange(-90, 91, 30)

    lon_c = np.arange(0, 360, 40)
    lat_c = np.arange(-90, 91, 45)

    lon_d = np.arange(0, 360, 60)
    lat_d = np.arange(-90, 91, 60)

    model = MultiGridFGN(
        grid_lons=[lon_a, lon_b],
        grid_lats=[lat_a, lat_b],
        input_features_dims=[3, 3],
        output_features_dims=[4, 2, 3],
        noise_dimension=4,
        hidden_dims=[8, 16],
        num_blocks=2,
        num_heads=2,
        splits=0,
        num_hops=1,
        output_grid_lons=[lon_c, lon_d, lon_a],
        output_grid_lats=[lat_c, lat_d, lat_a],
    )

    input_a = torch.randn(2, len(lon_a), len(lat_a), 3)
    input_b = torch.randn(2, len(lon_b), len(lat_b), 3)

    outputs = model([input_a, input_b], num_ensemble=2)

    assert len(outputs) == 3
    assert outputs[0].shape == (2, 2, len(lon_c), len(lat_c), 4)
    assert outputs[1].shape == (2, 2, len(lon_d), len(lat_d), 2)
    assert outputs[2].shape == (2, 2, len(lon_a), len(lat_a), 3)

    assert all(torch.isfinite(output).all() for output in outputs)


@pytest.mark.parametrize(
    "output_lons, output_lats, output_dims",
    [
        ([np.arange(0, 360, 40)], None, [4]),
        (None, [np.arange(-90, 91, 45)], [4]),
        ([], [], []),
        ([np.arange(0, 360, 40)], [], [4]),
        (
            [np.arange(0, 360, 40)],
            [np.arange(-90, 91, 45)],
            [4, 2],
        ),
    ],
)
def test_multigrid_fgn_invalid_output_configuration(output_lons, output_lats, output_dims):
    """Reject inconsistent output-grid configurations."""
    lon = np.arange(0, 360, 30)
    lat = np.arange(-90, 91, 30)

    with pytest.raises(ValueError):
        MultiGridFGN(
            grid_lons=[lon, lon],
            grid_lats=[lat, lat],
            input_features_dims=[3, 3],
            output_features_dims=output_dims,
            noise_dimension=4,
            hidden_dims=[8, 16],
            output_grid_lons=output_lons,
            output_grid_lats=output_lats,
        )


def test_multigrid_fgn_independent_coordinate_order(monkeypatch):
    """Verify longitude-latitude ordering for independent grids."""
    lon = np.arange(0, 360, 90)
    lat = np.arange(-90, 91, 90)

    model = MultiGridFGN(
        grid_lons=[lon, lon],
        grid_lats=[lat, lat],
        input_features_dims=[1, 1],
        output_features_dims=[1],
        noise_dimension=4,
        hidden_dims=[8, 16],
        num_blocks=2,
        num_heads=2,
        splits=0,
        num_hops=1,
        output_grid_lons=[lon],
        output_grid_lats=[lat],
    )

    node_count = len(lon) * len(lat)
    node_values = torch.arange(node_count, dtype=torch.float32)

    grid_input = node_values.reshape(1, len(lat), len(lon), 1).transpose(1, 2)

    original_encode = model._encode_grid

    def check_encode(index, features):
        torch.testing.assert_close(features[0, :, 0], node_values)
        return original_encode(index, features)

    def mock_decode(index, latent_mesh, latent_grid):
        return node_values.reshape(1, node_count, 1)

    monkeypatch.setattr(model, "_encode_grid", check_encode)
    monkeypatch.setattr(model, "_decode_grid", mock_decode)

    outputs = model([grid_input, grid_input], num_ensemble=1)

    torch.testing.assert_close(outputs[0][:, 0], grid_input)
