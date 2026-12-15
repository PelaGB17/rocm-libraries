# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""HIP launch limits the host-side plans and spec validators check a grid
against. Host arithmetic only: no kernel reads them, so they never change the
emitted IR.

C twin: ``rocke/launch_limits.h`` (``ROCKE_HIP_GRID_YZ_MAX``); a test pins the
two together.
"""

from __future__ import annotations

__all__ = ["HIP_GRID_YZ_MAX"]

#: The largest ``gridDim.y`` / ``gridDim.z`` a HIP launch takes (x is bounded
#: by the dispatch's total work-item count instead).
HIP_GRID_YZ_MAX = 65535
