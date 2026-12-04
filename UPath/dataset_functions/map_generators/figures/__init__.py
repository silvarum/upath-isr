# map_generators/pfu/__init__.py
import inspect
from .beta                 import generate_beta
from .beta_figures         import generate_beta_figures

__all__ = [
    "generate_beta",
    "generate_beta_figures",
]

figures = {
    func_name.replace("generate_", "").lower(): func
    for func_name, func in globals().items()
    if inspect.isfunction(func) and func_name.startswith("generate_")
}
