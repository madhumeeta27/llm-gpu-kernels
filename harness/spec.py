"""Load kernel specifications and turn them into C, CUDA and Python signatures."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
KERNEL_DIR = ROOT / "kernels"
KERNELS = ["triad", "dot", "stencil2d", "spmv", "gemm", "nbody"]
BACKENDS = ["cuda", "acc", "numba"]
EXT = {"cuda": ".cu", "acc": ".c", "numba": ".py", "serial": ".c"}

C_TYPE = {"float32": "float", "int32": "int"}
NP_TYPE = {"float32": "float32", "int32": "int32"}


def load_kernel(name):
    path = KERNEL_DIR / name / "kernel.py"
    spec = importlib.util.spec_from_file_location(f"kernel_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arrays(spec):
    return [a for a in spec["args"] if a["kind"] == "array"]


def scalars(spec):
    return [a for a in spec["args"] if a["kind"] == "scalar"]


def c_param(arg, restrict=""):
    t = C_TYPE[arg["dtype"]]
    if arg["kind"] == "scalar":
        return f"{t} {arg['name']}"
    const = "const " if arg["dir"] == "in" else ""
    return f"{const}{t} *{restrict}{arg['name']}"


def c_signature(spec):
    params = ", ".join(c_param(a) for a in spec["args"])
    return f"void {spec['name']}({params})"


def py_signature(spec):
    return f"def run({', '.join(a['name'] for a in spec['args'])}):"


def eval_expr(expr, scalar_values):
    """Evaluate a size or cost expression such as 'nx * ny' with Python ints."""
    env = {k: int(v) if hasattr(v, "__int__") else v for k, v in scalar_values.items()}
    return eval(expr, {"__builtins__": {}}, env)


def ref_source(name):
    return (KERNEL_DIR / name / "ref.c").read_text()


def expert_impls(name, backend):
    """Expert implementations for one backend: {variant_name: path}."""
    d = KERNEL_DIR / name / "expert"
    out = {}
    for p in sorted(d.glob(f"{backend}*{EXT[backend]}")):
        out[p.stem] = p
    return out
