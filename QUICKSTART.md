# Run PAGP Lab on Windows

Open PowerShell in the repository root. Install Node.js 18 or newer, then run `npm.cmd --prefix frontend ci` once.

## Frontend

```powershell
npm.cmd --prefix frontend run dev
```

Open [the simulator](http://localhost:5173/#simulator) or use the URL Vite prints. Select **GPU internals**, choose a kernel and press **Play**. The simulator, recorded results and presentation run without Python or CUDA.

## Optional Python backend

To serve the dashboard and the local CUDA API together, install Python 3.11 and run these commands from the repository root. You only need the install command once.

```powershell
py -3.11 -m pip install -r requirements-live.txt
py -3.11 -m harness.live
```

Open [the dashboard](http://127.0.0.1:8765/#simulator). This command also builds the frontend. For frontend development, you can run Vite in a separate terminal.

Hardware benchmarks require an NVIDIA GPU, its driver, the CUDA Toolkit, Visual Studio C++ Build Tools and GCC. See [the benchmark commands](README.md#running-pieces-by-hand).

Press **Ctrl+C** in each running terminal to stop the project.
