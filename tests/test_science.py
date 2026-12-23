import json
from dataclasses import replace

import numpy as np
import pytest

from cell_donut import (
    CellDonut,
    PipelineConfig,
    PreprocessConfig,
    TrainingConfig,
    compute_persistence,
    spectral_resistance,
    synthetic_cycle,
)
from cell_donut.cycle import Cycle
from cell_donut.data import Preprocessor
from cell_donut.tuning import circular_order_score, tune


@pytest.fixture(scope="module")
def fitted():
    data = synthetic_cycle(n_cells=160, seed=0)
    return data, CellDonut().fit(data.X, sampling_design="natural")


@pytest.mark.parametrize("corrected", [True, False])
def test_spectral_formula_matches_laplacian_resistance(corrected):
    data = synthetic_cycle(n_cells=60)
    D, A = spectral_resistance(data.X, knn=8, corrected=corrected)
    deg = A.sum(1)
    Lplus = np.linalg.pinv(np.diag(deg) - A)
    reference = np.diag(Lplus)[:, None] + np.diag(Lplus)[None, :] - 2 * Lplus
    if corrected:
        reference -= 1 / deg[:, None] + 1 / deg[None, :]
        reference += 2 * A / (deg[:, None] * deg[None, :])
    np.fill_diagonal(reference, 0)
    reference /= np.median(reference[np.triu_indices(len(A), 1)])
    np.testing.assert_allclose(D, reference, atol=1e-10)


def test_disconnected_graph_does_not_fabricate_distances():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(size=(20, 2)), rng.normal(size=(20, 2)) + 100]
    with pytest.raises(ValueError, match="components"):
        spectral_resistance(X, knn=3)


def test_persistence_can_be_inspected_without_coordinate_fitting():
    import matplotlib.pyplot as plt

    from cell_donut.plotting import plot_persistence

    data = synthetic_cycle(n_cells=60)
    result = compute_persistence(data.X)
    assert result.diagrams[1].shape[1] == 2
    assert result.distance.shape == (60, 60)
    ax = plot_persistence(result)
    assert len(ax.collections) > 0
    plt.close(ax.figure)
    result.diagrams[1][0, 1] = np.inf
    ax = plot_persistence(result)
    assert any("Unresolved" in c.get_label() for c in ax.collections)
    plt.close(ax.figure)


def test_persistent_integer_cocycle_and_phase(fitted):
    data, model = fitted
    r = model.result_.topology
    assert r.interval[0] < r.epsilon < r.interval[1]
    assert r.diagnostics["integer_lift_valid"]
    assert r.diagnostics["triangles_checked"] > 0
    assert circular_order_score(model.result_.theta, data.theta) > 0.9
    assert np.all((r.theta >= 0) & (r.theta < 2 * np.pi))


def test_preprocessing_reused_and_input_unchanged():
    X = np.random.default_rng(0).poisson(5, size=(50, 12)).astype(float)
    original = X.copy()
    prep = Preprocessor(PreprocessConfig(input_kind="counts", n_components=4))
    transformed = prep.fit_transform(X)
    np.testing.assert_allclose(prep.transform(X), transformed, atol=1e-12)
    np.testing.assert_array_equal(X, original)
    assert prep.inverse_vectors(np.zeros((3, 4))).shape == (3, 12)
    with pytest.raises(ValueError, match="original order"):
        prep.transform(X[:, :-1])


def test_dataframe_feature_identity_is_checked():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame(
        np.random.default_rng(0).normal(size=(30, 3)), columns=["A", "B", "C"]
    )
    prep = Preprocessor()
    prep.fit_transform(X)
    with pytest.raises(ValueError, match="names and order"):
        prep.transform(X[["C", "B", "A"]])


def test_constant_flux_and_period_scaling(fitted):
    _, model = fitted
    cycle = model.cycle_
    tangent = cycle.tangents
    angular_speed = (cycle.velocities * tangent).sum(1) / (tangent**2).sum(1)
    np.testing.assert_allclose(
        angular_speed * cycle.density, 1 / cycle.config.period, atol=1e-10
    )
    slow = Cycle(
        model.result_.coordinates, model.result_.theta, replace(cycle.config, period=2)
    )
    np.testing.assert_allclose(slow.velocities, cycle.velocities / 2, atol=1e-10)
    assert abs(model.result_.diagnostics["median_winding"] - 1) < 0.02
    assert model.result_.diagnostics["median_cycle_closure"] < 0.02


def test_constant_speed_mode_does_not_use_sampling_density(fitted):
    _, model = fitted
    constant = Cycle(
        model.result_.coordinates,
        model.result_.theta,
        replace(model.cycle_.config, speed_profile="constant"),
    )
    speeds = np.linalg.norm(constant.velocities, axis=1)
    np.testing.assert_allclose(
        speeds, constant.length / constant.config.period, rtol=1e-7
    )


def test_loop_following_detects_stalling_and_tolerates_speed_change(
    fitted, monkeypatch
):
    _, model = fitted
    original = model._predict_fit
    good = model.evaluate_loop_following(periods=2, steps_per_period=96)
    assert good["circulating_seed_fraction"] == 1
    with monkeypatch.context() as patch:
        patch.setattr(
            model, "_predict_fit", lambda X, baseline=False: 2 * original(X, baseline)
        )
        fast = model.evaluate_loop_following(periods=2, steps_per_period=192)
        assert fast["circulating_seed_fraction"] == 1
        assert fast["median_abs_winding"] > good["median_abs_winding"]
    with monkeypatch.context() as patch:
        patch.setattr(model, "_predict_fit", lambda X, baseline=False: np.zeros_like(X))
        stalled = model.evaluate_loop_following(periods=2, steps_per_period=32)
        assert not stalled["loop_following_passed"]
        assert "incomplete_circulation_or_stalling" in stalled["loop_following_flags"]


def test_loop_following_detects_escape_from_curve(fitted, monkeypatch):
    _, model = fitted
    with monkeypatch.context() as patch:
        patch.setattr(model, "_predict_fit", lambda X, baseline=False: X)
        escaped = model.evaluate_loop_following(periods=2, steps_per_period=48)
        assert not escaped["loop_following_passed"]
        assert "trajectories_leave_loop_tube" in escaped["loop_following_flags"]


def test_reversal_changes_winding_and_velocity(fitted):
    _, model = fitted
    reverse = Cycle(
        model.result_.coordinates,
        model.result_.theta,
        replace(model.cycle_.config, orientation=-1),
    )
    np.testing.assert_allclose(reverse.velocities, -model.cycle_.velocities, atol=1e-10)


def test_transport_balanced_with_explicit_time(fitted):
    _, model = fitted
    t = model.result_.transport
    mass = np.full(len(t.plan), 1 / len(t.plan))
    np.testing.assert_allclose(t.plan.sum(0), mass, atol=1e-5)
    np.testing.assert_allclose(t.plan.sum(1), mass, atol=1e-5)
    np.testing.assert_allclose(t.velocity * t.time_step, t.displacement)
    assert t.diagnostics["forward_mass"] > 0.9


def test_prediction_space_and_local_phase_support(fitted):
    data, model = fitted
    np.testing.assert_allclose(model.predict(data.X), model.result_.velocity)
    assert model.predict(data.X[:3], space="transformed_expression").shape == (3, 12)
    np.testing.assert_allclose(
        model.circular_coordinate(data.X), model.result_.theta, atol=1e-8
    )
    with pytest.raises(ValueError, match="support"):
        model.circular_coordinate(np.full((1, 12), 1000))


def test_topology_only_and_sampling_design(fitted):
    data, _ = fitted
    model = CellDonut().fit_coordinates(data.X)
    assert model.theta_.shape == (len(data.X),)
    assert model.circular_coordinate(data.X[:2]).shape == (2,)
    with pytest.raises(RuntimeError):
        model.predict(data.X)
    with pytest.raises(ValueError, match="importance weights"):
        CellDonut().fit(data.X, sampling_design="stratified")


def test_portable_export(fitted, tmp_path):
    _, model = fitted
    model.result_.save(tmp_path)
    with np.load(tmp_path / "result.npz", allow_pickle=False) as result:
        np.testing.assert_array_equal(result["theta"], model.result_.theta)
    assert json.loads((tmp_path / "run.json").read_text())["config"]["seed"] == 0


def test_anndata_adapter_preserves_input_and_identity(fitted):
    ad = pytest.importorskip("anndata")
    data, _ = fitted
    a = ad.AnnData(data.X)
    model = CellDonut().fit_anndata(a, sampling_design="natural")
    output = model.write_anndata(a)
    assert "cell_donut_velocity" in output.obsm
    assert "cell_donut_velocity" not in a.obsm
    with pytest.raises(ValueError, match="identifiers"):
        model.write_anndata(a[::-1])


def test_tuning_records_failures_without_fabricating_scores(tmp_path):
    data = synthetic_cycle(n_cells=60)
    trials = tune(
        data.X,
        {"topology.knn": [100]},
        seeds=(0,),
        output=tmp_path,
        sampling_design="natural",
    )
    assert trials[0]["status"] == "failed"
    assert trials[0]["score"] is None
    assert (tmp_path / "trials.json").exists()


def test_trial_summary_does_not_select_a_lucky_seed():
    from cell_donut.tuning import summarize_trials

    rows = [
        dict(parameters={"cycle.attraction": 1}, seed=0, status="ok", score=10.0),
        dict(parameters={"cycle.attraction": 1}, seed=1, status="failed", score=None),
        dict(parameters={"cycle.attraction": 2}, seed=0, status="ok", score=-1.0),
        dict(parameters={"cycle.attraction": 2}, seed=1, status="ok", score=-2.0),
    ]
    summary = summarize_trials(rows)
    assert summary[0]["parameters"]["cycle.attraction"] == 2
    assert summary[1]["pass_rate"] == 0.5


def test_mesc_binary_loader_preserves_cell_and_gene_order(tmp_path):
    from cell_donut.datasets import load_mesc

    values = np.arange(12.0, dtype="<f8").reshape(3, 4)
    header = (3).to_bytes(4, "little") + (4).to_bytes(4, "little")
    (tmp_path / "mesc-tpm-value.bin").write_bytes(header + values.tobytes())
    (tmp_path / "mesc-tpm-name.txt").write_text("A\tB\tC\nc1\tc2\tc3\tc4\n")
    (tmp_path / "mesc-tpm-label.txt").write_text(
        "\tc1\tc2\tc3\tc4\nstage\tG1\tS\tG2\tG1\n"
    )
    data = load_mesc(tmp_path)
    np.testing.assert_array_equal(data.X, values.T)
    assert data.cell_ids.tolist() == ["c1", "c2", "c3", "c4"]
    assert data.metadata["sampling_design"] == "stratified"


def test_sceu_loader_verifies_total_rna_and_experiment(tmp_path):
    ad = pytest.importorskip("anndata")
    from scipy import sparse

    from cell_donut.datasets import load_sceu

    X = np.ones((12, 5), dtype=np.float32)
    a = ad.AnnData(sparse.csr_matrix(X * 4))
    for key in ("sl", "su", "ul", "uu"):
        a.layers[key] = sparse.csr_matrix(X)
    a.obs["exp_type"] = ["Pulse"] * 8 + ["Chase"] * 4
    a.obs["time"] = "30"
    a.obs["Cell_cycle_relativePos"] = np.arange(12) / 12
    path = tmp_path / "rpe1.h5ad"
    a.write_h5ad(path)
    data = load_sceu(path)
    assert data.X.shape == (8, 5)
    np.testing.assert_allclose(data.labels, np.arange(8) / 12 * 2 * np.pi)


def test_sinkhorn_shared_geometry_and_gradients():
    torch = pytest.importorskip("torch")
    from cell_donut.neural import sinkhorn_divergence

    x = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    zero = sinkhorn_divergence(x, x, iterations=100)
    assert abs(float(zero.detach())) < 1e-6
    loss = sinkhorn_divergence(x, x.detach() + 2, iterations=100)
    assert float(loss.detach()) > 0.1
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_neural_spline_and_exact_profile_period(fitted):
    torch = pytest.importorskip("torch")
    from cell_donut.neural import NeuralField

    _, model = fitted
    field = NeuralField(model.cycle_)
    theta = torch.linspace(0, 2 * np.pi, 513)[:-1]
    for derivative in (0, 1, 2):
        expected = model.cycle_.spline(theta.numpy(), derivative)
        np.testing.assert_allclose(
            field.spline(theta, derivative).detach().numpy(), expected, atol=2e-5
        )
    with torch.no_grad():
        field.speed_net[-1].weight.fill_(0.2)
    speed = field.angular_speed(field.grid)
    period = (2 * np.pi / len(speed) / speed).sum()
    assert float(period.detach()) == pytest.approx(model.config.cycle.period, rel=2e-5)


def test_neural_training_uses_graph_initialization_and_flux_anchor():
    pytest.importorskip("torch")
    data = synthetic_cycle(n_cells=100, density_modulation=0.2)
    cfg = replace(
        PipelineConfig(),
        training=TrainingConfig(
            epochs=2, init_epochs=2, steps=16, batch_size=12, sinkhorn_iterations=15
        ),
    )
    model = CellDonut(cfg).fit(data.X, sampling_design="natural")
    assert len(model.result_.history["initialization"]) == 2
    assert len(model.result_.history["flux"]) == 2
    assert np.isfinite(model.result_.velocity).all()
    assert abs(model.result_.diagnostics["median_winding"] - 1) < 0.05
