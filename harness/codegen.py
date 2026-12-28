"""Generate the C/OpenACC and CUDA driver programs that wrap one implementation.

A driver reads the input arrays from a binary file, scalars from the command
line, calls the kernel `warmup` times, then times `reps` calls, writes the
output arrays and prints one line: RESULT {json}.

Usage: ./driver <in.bin> <out.bin> <reps> <warmup> <scalar1> <scalar2> ...
"""
from .spec import C_TYPE, arrays, scalars

_COMMON = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int drv_cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void *drv_read(FILE *f, size_t bytes)
{
    void *p = malloc(bytes ? bytes : 1);
    if (fread(p, 1, bytes, f) != bytes) { fprintf(stderr, "driver: short read\n"); exit(3); }
    return p;
}

static void drv_report(double *t, int reps)
{
    qsort(t, reps, sizeof(double), drv_cmp);
    double med = reps % 2 ? t[reps / 2] : 0.5 * (t[reps / 2 - 1] + t[reps / 2]);
    printf("RESULT {\"median_ms\": %.6f, \"min_ms\": %.6f, \"max_ms\": %.6f, \"reps\": %d}\n",
           med, t[0], t[reps - 1], reps);
}
"""


def _parse_scalars(spec, first_index=5):
    lines = []
    for i, s in enumerate(scalars(spec)):
        conv = "atof" if s["dtype"] == "float32" else "atoi"
        lines.append(f"    {C_TYPE[s['dtype']]} {s['name']} = ({C_TYPE[s['dtype']]}){conv}(argv[{first_index + i}]);")
    return "\n".join(lines)


def _host_arrays(spec):
    lines = ["    FILE *drv_fin = fopen(argv[1], \"rb\");",
             "    if (!drv_fin) { fprintf(stderr, \"driver: cannot open input\\n\"); return 2; }"]
    for a in arrays(spec):
        t = C_TYPE[a["dtype"]]
        n = f"(size_t)({a['len']})"
        if a["dir"] == "in":
            lines.append(f"    {t} *{a['name']} = ({t} *)drv_read(drv_fin, sizeof({t}) * {n});")
        else:
            lines.append(f"    {t} *{a['name']} = ({t} *)calloc({n} ? {n} : 1, sizeof({t}));")
    lines.append("    fclose(drv_fin);")
    return "\n".join(lines)


def _write_outputs(spec, prefix=""):
    lines = ["    FILE *drv_fout = fopen(argv[2], \"wb\");"]
    for a in arrays(spec):
        if a["dir"] != "in":
            t = C_TYPE[a["dtype"]]
            lines.append(f"    fwrite({a['name']}, sizeof({t}), (size_t)({a['len']}), drv_fout);")
    lines.append("    fclose(drv_fout);")
    return "\n".join(lines)


def _call(spec, prefix=""):
    names = []
    for a in spec["args"]:
        names.append(prefix + a["name"] if a["kind"] == "array" else a["name"])
    return f"{spec['name']}({', '.join(names)});"


def c_driver(spec, impl_path):
    """Driver for the serial reference and OpenACC versions (one source for both)."""
    nsc = len(scalars(spec))
    copyin = ", ".join(f"{a['name']}[0:({a['len']})]" for a in arrays(spec) if a["dir"] == "in")
    copyout = ", ".join(f"{a['name']}[0:({a['len']})]" for a in arrays(spec) if a["dir"] != "in")
    data = "#pragma acc data"
    if copyin:
        data += f" copyin({copyin})"
    if copyout:
        data += f" copyout({copyout})"
    return f"""/* Generated driver. Do not edit. */
{_COMMON}
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

static double drv_now_ms(void)
{{
#ifdef _WIN32
    LARGE_INTEGER ticks, frequency;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&ticks);
    return 1e3 * (double)ticks.QuadPart / frequency.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
#endif
}}

#include "{impl_path}"

int main(int argc, char **argv)
{{
    if (argc < {5 + nsc}) {{ fprintf(stderr, "usage: in out reps warmup scalars...\\n"); return 1; }}
    int drv_reps = atoi(argv[3]), drv_warm = atoi(argv[4]);
{_parse_scalars(spec)}
{_host_arrays(spec)}
    double *drv_t = (double *)malloc(sizeof(double) * (drv_reps > 0 ? drv_reps : 1));
{data}
    {{
        for (int drv_w = 0; drv_w < drv_warm; drv_w++) {_call(spec)}
        for (int drv_r = 0; drv_r < drv_reps; drv_r++) {{
            double drv_t0 = drv_now_ms();
            {_call(spec)}
#pragma acc wait
            drv_t[drv_r] = drv_now_ms() - drv_t0;
        }}
    }}
{_write_outputs(spec)}
    drv_report(drv_t, drv_reps);
    return 0;
}}
"""


def cuda_driver(spec, impl_path):
    nsc = len(scalars(spec))
    alloc, copy_in, copy_out = [], [], []
    for a in arrays(spec):
        t = C_TYPE[a["dtype"]]
        n = f"(size_t)({a['len']})"
        alloc.append(f"    {t} *d_{a['name']} = 0; DRV_CK(cudaMalloc((void **)&d_{a['name']}, sizeof({t}) * ({n} ? {n} : 1)));")
        if a["dir"] == "in":
            copy_in.append(f"    DRV_CK(cudaMemcpy(d_{a['name']}, {a['name']}, sizeof({t}) * {n}, cudaMemcpyHostToDevice));")
        else:
            copy_in.append(f"    DRV_CK(cudaMemset(d_{a['name']}, 0, sizeof({t}) * {n}));")
            copy_out.append(f"    DRV_CK(cudaMemcpy({a['name']}, d_{a['name']}, sizeof({t}) * {n}, cudaMemcpyDeviceToHost));")
    nl = "\n"
    return f"""/* Generated driver. Do not edit. */
#include <cuda_runtime.h>
{_COMMON}
#define DRV_CK(x) do {{ cudaError_t drv_e = (x); if (drv_e != cudaSuccess) {{ \\
    fprintf(stderr, "CUDA error: %s (%s:%d)\\n", cudaGetErrorString(drv_e), __FILE__, __LINE__); exit(4); }} }} while (0)

#include "{impl_path}"

int main(int argc, char **argv)
{{
    if (argc < {5 + nsc}) {{ fprintf(stderr, "usage: in out reps warmup scalars...\\n"); return 1; }}
    int drv_reps = atoi(argv[3]), drv_warm = atoi(argv[4]);
{_parse_scalars(spec)}
{_host_arrays(spec)}
{nl.join(alloc)}
{nl.join(copy_in)}
    double *drv_t = (double *)malloc(sizeof(double) * (drv_reps > 0 ? drv_reps : 1));
    cudaEvent_t drv_e0, drv_e1;
    DRV_CK(cudaEventCreate(&drv_e0));
    DRV_CK(cudaEventCreate(&drv_e1));
    for (int drv_w = 0; drv_w < drv_warm; drv_w++) {_call(spec, "d_")}
    DRV_CK(cudaGetLastError());
    DRV_CK(cudaDeviceSynchronize());
    for (int drv_r = 0; drv_r < drv_reps; drv_r++) {{
        DRV_CK(cudaEventRecord(drv_e0));
        {_call(spec, "d_")}
        DRV_CK(cudaEventRecord(drv_e1));
        DRV_CK(cudaEventSynchronize(drv_e1));
        float drv_ms = 0.0f;
        DRV_CK(cudaEventElapsedTime(&drv_ms, drv_e0, drv_e1));
        drv_t[drv_r] = drv_ms;
    }}
    DRV_CK(cudaGetLastError());
    DRV_CK(cudaDeviceSynchronize());
{nl.join(copy_out)}
{_write_outputs(spec)}
    drv_report(drv_t, drv_reps);
    return 0;
}}
"""
