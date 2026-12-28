# Run PAGP Lab on Windows

Open PowerShell in the project folder. Run all commands from the repository root.

## First-time setup

Install Node.js 18 or newer and Python 3.11. Live CUDA runs also need an NVIDIA GPU, its driver, the CUDA Toolkit, Visual Studio C++ Build Tools and GCC.

```powershell
npm.cmd --prefix frontend ci
py -3.11 -m pip install -r requirements-live.txt
```

## Start the frontend and backend together

```powershell
py -3.11 -m harness.live
```

Keep this terminal open. The Python backend builds and serves the frontend on port 8765.

- [3D Demo](http://127.0.0.1:8765/#demo) — Choose **Small input**, **All six** and **Run demo** to see simulated threads and warps alongside live GPU measurements.
- [Live GPU](http://127.0.0.1:8765/#live) — Run CUDA benchmarks and export results.

## Develop the frontend separately

Leave the backend running. Open a second PowerShell terminal in the repository root and start Vite.

```powershell
npm.cmd --prefix frontend run dev
```

Open [the frontend](http://localhost:5173/) or use the URL Vite prints. The simulator and recorded results also work with the frontend alone.

Press **Ctrl+C** in each running terminal to stop the project.
