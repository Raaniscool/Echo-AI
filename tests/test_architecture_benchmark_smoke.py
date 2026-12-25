import numpy as np

from echo_bench.data import make_train_test
from echo_bench.models import MODEL_FACTORIES
from echo_bench.runner import run_benchmark


def test_dataset_is_deterministic_and_well_shaped():
    x1, y1, _, _ = make_train_test(80, 30, seed=123)
    x2, y2, _, _ = make_train_test(80, 30, seed=123)
    assert x1.shape == (80, 6, 8)
    assert y1.shape == (80,)
    assert np.array_equal(x1, x2)
    assert np.array_equal(y1, y2)


def test_each_architecture_fits_and_predicts():
    x_train, y_train, x_test, _ = make_train_test(120, 20, seed=7, task="parity")
    for name, factory in MODEL_FACTORIES.items():
        model = factory(seed=11)
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        assert prediction.shape == (20,), name
        assert np.issubdtype(prediction.dtype, np.integer), name
        assert np.all((prediction >= 0) & (prediction < 2)), name


def test_runner_returns_all_models():
    report = run_benchmark(task="parity", train_size=100, test_size=25, seed=5)
    assert len(report["results"]) == 10
    assert {row["model"] for row in report["results"]} == set(MODEL_FACTORIES)
    assert all(0.0 <= row["accuracy"] <= 1.0 for row in report["results"])


def test_token_presence_task_has_binary_labels():
    x_train, y_train, x_test, y_test = make_train_test(
        80, 30, seed=19, task="token_presence"
    )
    assert x_train.shape == (80, 6, 8)
    assert x_test.shape == (30, 6, 8)
    assert set(np.unique(y_train)).issubset({0, 1})
    assert set(np.unique(y_test)).issubset({0, 1})
