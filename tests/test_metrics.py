from typing import Tuple, List

import tests  # otherwise coverage warns

import pytest
import sklearn
import numpy as np
import scipy
import torch.autograd.graph
import torchmetrics
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from probmetrics.calibrators import Calibrator, VennAbersCalibrator, MulticlassOneVsRestCalibrator, \
    BinaryVennAbersCalibrator, MulticlassOneVsOneCalibrator, SklearnCalibrator, get_calibrator
from probmetrics.distributions import CategoricalDirac, CategoricalProbs
from probmetrics.metrics import BrierLoss, Metrics, MetricsWithCalibration, Metric, AUROCOneVsRestSklearn, \
    AUROCOneVsRest, Accuracy, TorchmetricsClassificationMetric, LogLoss, ClippedLogLoss
from probmetrics.splitters import CVSplitter, AllSplitter

from test_calibrators import calib_dataset


@pytest.mark.parametrize('n_samples', [1, 4])
def test_binary_brier_reductions(n_samples: int):
    labels = torch.tensor([0, 1, 0, 1])[:n_samples]
    probabilities = torch.tensor([0.1, 0.4, 0.7, 0.8])[:n_samples]
    weights = torch.tensor([1., 0., 2., 1.])[:n_samples]
    y_true = CategoricalDirac(labels, n_classes=2)
    y_pred = CategoricalProbs(probabilities)
    metric = BrierLoss(binary_as_multiclass=False)

    individual = metric.compute(y_true, y_pred, reduction='none')
    torch.testing.assert_close(individual, (probabilities - labels).square())

    expected = brier_score_loss(labels.numpy(), probabilities.numpy(), pos_label=1)
    assert metric.compute(y_true, y_pred).item() == pytest.approx(expected)
    assert BrierLoss().compute(y_true, y_pred).item() == pytest.approx(2 * expected)

    weighted = brier_score_loss(labels.numpy(), probabilities.numpy(), sample_weight=weights.numpy(), pos_label=1)
    assert metric.compute(y_true, y_pred, weights=weights).item() == pytest.approx(weighted)


# possible tests:
# test metrics vs sklearn or torchmetrics implementations
# test that the returned names are the same as get_names() etc.
# test missing classes / small dataset sizes?


@pytest.mark.parametrize('metrics', [
    [AUROCOneVsRestSklearn(), AUROCOneVsRest()],
    [Accuracy(), TorchmetricsClassificationMetric('accuracy_torchmetrics', False, torchmetrics.Accuracy)],
    [LogLoss(), ClippedLogLoss(clip_threshold=0.0)]
])
def test_metrics_equal(metrics: List[Metric], calib_dataset: Tuple[np.ndarray, np.ndarray]):
    X, y = calib_dataset
    n_classes = X.shape[-1]
    y_true = CategoricalDirac(torch.as_tensor(y), n_classes=n_classes)
    y_pred = CategoricalProbs(torch.as_tensor(X))

    results = [metric.compute(y_true, y_pred) for metric in metrics]

    for i in range(1, len(results)):
        np.testing.assert_allclose(results[i], results[0], atol=1e-7)


@pytest.mark.parametrize('metrics', [
    Metrics.from_names(
        ['logloss', 'brier', 'accuracy', 'class-error', 'auroc-ovr', 'auroc-ovr-sklearn', 'auroc-ovo-sklearn',
         'logloss-clip1e-06', 'smece', 'ece-15', 'rmsce-15', 'mce-15',
         'mpn_logloss', 'mpn_brier', 'mpn_accuracy']),
    MetricsWithCalibration(Metrics.from_names(['logloss', 'brier', 'accuracy', 'class-error', 'proper-L2', 'proper-Linf']),
                           calibrator=get_calibrator('temp-scaling'), val_splitter=CVSplitter(n_cv=5)),
    MetricsWithCalibration(Metrics.from_names(['logloss', 'brier', 'accuracy', 'class-error', 'proper-L2', 'proper-Linf']),
                           calibrator=get_calibrator('temp-scaling'), val_splitter=AllSplitter()),
])
def test_metrics_names(metrics: Metrics, calib_dataset: Tuple[np.ndarray, np.ndarray]):
    X, y = calib_dataset
    n_classes = X.shape[-1]
    y_true = CategoricalDirac(torch.as_tensor(y), n_classes=n_classes)
    y_pred = CategoricalProbs(torch.as_tensor(X))

    results = metrics.compute_all(y_true, y_pred)

    assert set(results.keys()) == set(metrics.get_names())
