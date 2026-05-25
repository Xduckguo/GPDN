# 先加载 C 扩展子模块，再导入 roi_align.py；否则 roi_align.py 里 from . import Align1D
# 会在父包 __init__ 未完成时执行，触发 partially initialized 循环导入。
from importlib import import_module

try:
    import_module(__name__ + '.Align1D')
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        'ROIAlign CUDA extension Align1D is missing (build with the same Python as training). '
        'From repo root, with nvcc and CUDA-enabled PyTorch:\n'
        '  cd models/ops && python setup.py build_ext --inplace\n'
        'Expect: models/ops/roi_align/Align1D.*.so (cpython tag must match python --version).'
    ) from e

from .roi_align import ROIAlign

# __all__ = ['roi_pool', 'ROIAlign']