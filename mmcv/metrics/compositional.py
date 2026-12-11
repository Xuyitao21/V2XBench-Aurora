# Copyright The PyTorch Lightning team.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# limitations under the License.
from typing import Callable, Union

import torch
from torchmetrics.metric import CompositionalMetric as _CompositionalMetric

from .metric import Metric
from .distributed import rank_zero_warn


class CompositionalMetric(_CompositionalMetric):
    r"""
    This implementation refers to :class:`~torchmetrics.metric.CompositionalMetric`.

    .. warning:: This metric is deprecated, use ``torchmetrics.metric.CompositionalMetric``. Will be removed in v1.5.0.
    """

    def __init__(
        self,
        operator: Callable,
        metric_a: Union[Metric, int, float, torch.Tensor],
        metric_b: Union[Metric, int, float, torch.Tensor, None],
    ):
        rank_zero_warn(
            "This `Metric` was deprecated since v1.3.0 in favor of `torchmetrics.Metric`."
            " It will be removed in v1.5.0", DeprecationWarning
        )
        super().__init__(operator=operator, metric_a=metric_a, metric_b=metric_b)
