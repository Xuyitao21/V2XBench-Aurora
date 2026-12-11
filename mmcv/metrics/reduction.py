# Copyright The PyTorch Lightning team.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# limitations under the License.
import torch

from .utils import reduce as __reduce
from .distributed import rank_zero_warn

def reduce(to_reduce: torch.Tensor, reduction: str) -> torch.Tensor:
    rank_zero_warn(
        "This `reduce` was deprecated in v1.1.0 in favor of"
        " `mmcv.pytorch_lightning.metrics.utils import reduce`."
        " It will be removed in v1.3.0", DeprecationWarning
    )
    return __reduce(to_reduce=to_reduce, reduction=reduction)

