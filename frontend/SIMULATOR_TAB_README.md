# Simulator tab guide

The **Simulator** tab is an interactive teaching model for six parallel
algorithms. It has two views: **Algorithm** animates small numerical examples,
and **GPU internals** shows how this project's CUDA mappings could be
scheduled across a simplified GPU. Both views use deterministic inputs and
playable logical steps. Neither view compiles or executes the source code, and
neither estimates real GPU time.

## Open the Simulator

Choose **Simulator** in the navigation or open `/#simulator`. Select a kernel
using the buttons below the title. The selection is shared with the Code,
Roofline and T4 results tabs. Switch between **GPU internals** and **Algorithm**
in the title row; the selected kernel stays the same.

The **Lab guide** button explains basic controls and offers shortcuts into
kernel-specific examples. The guide's course-unit links select a kernel and
return to the simulator.

## Algorithm view

Algorithm mode builds a small numerical trace in JavaScript. Each frame is a
snapshot after one conceptual operation: a tile has loaded, a set of products
has been accumulated, or outputs have been written. The inputs are fixed for a
given setting, so replaying the same example produces the same values.

### Controls and display

- **Kernel settings** lets you choose the example size and a kernel-specific
  parameter, such as tile size, lanes per row or time step. Changing a setting
  rebuilds the trace and resets playback.
- **Play**, **Pause**, **Replay**, **Previous step**, **Next step** and the
  timeline move between frames. Playback speed changes only how quickly the
  animation advances.
- **Values** overlays cell values when the current example has grids. Hover or
  tap a cell to inspect its value and coordinates.
- **3D / 2D** changes the projection of grid examples. It changes how the same
  cells are drawn, not the calculation.
- **Focus mode** expands the workspace for a closer view.
- The side panel shows the current operation, a formula and a short explanation.
  The lower **Execution metrics** and comparison bars count work in the
  example. They are marked **Simulated** and are not timing measurements.

The grid renderer emphasizes active cells, tiles and halos. The Dot product
uses a reduction tree, while N-body shows body positions and recent trails
instead of a cell grid. The matrix and vector examples can show the equation
for a selected operation.

### A guided first session

Start with **Algorithm** and choose Vector triad. Leave its middle settings
selected, reset playback, and advance one step at a time. The first frame
highlights a group of neighboring input indices; the next frame shows the
corresponding output values. Use **Values** and inspect one highlighted cell
to connect the formula to a concrete result. Then change the number of threads
per block. The computed vector remains the same, but the batch count changes.
This separates the mathematical answer from one possible division of work.

Next, choose Matrix multiply. Compare a tile of 2 × 2 with a tile of 4 × 4
while holding the 8 × 8 matrix fixed. The same final C matrix is produced in
both cases. The modeled global input-read count falls from 512 to 256 because
the wider tile reuses each loaded value across more outputs. This is a useful
small experiment because only one parameter changes. It also exposes a
trade-off: wider tiles use more threads and more shared data, and the teaching
model's read count does not price those resources.

Finally switch to **GPU internals**, choose Dot product, press **Warp shuffle**
and step through the highlighted operation. Follow the selected lane and its
partner through the reduction. Use **Thread** to see a schematic path for the
selected thread, then return to **Warp** to see all 32 lanes together. Set
**Follow issue** off if you want to keep one warp selected while it waits.
The exercise links the scalar-level reduction tree in Algorithm mode to the
warp-level primitive in GPU internals without implying that the two diagrams
have identical sizes or timing.

### How an algorithm trace is built

Each experiment declares a list of supported sizes, a list of parameter
values, a formula and a builder. The settings initially select the middle
entry in each list. The builder creates deterministic input arrays, computes
the output, and records snapshots for the visualizer. Changing either setting
calls the builder again; it is not a live GPU launch and it does not modify
the benchmark archive.

Frames are intentionally coarse. For example, a GEMM frame can represent
loading one pair of input tiles or accumulating a whole tile's worth of
products, not a single machine instruction. A Triad frame covers a batch of
indices. A Dot frame represents a full pairwise reduction level. A stencil
frame covers the tile's load or its calculation and write. A SpMV frame
represents one gather round across the rows, followed by a row-sum frame.
N-body has an initial assignment frame and one frame per integration step.
This common interface makes playback consistent even though the methods have
different mathematical structure.

The renderer receives frame data rather than performing the calculations
itself. Grid frames provide cell values, active indices, optional halo
indices, and the operation label. The Dot tree receives its complete sequence
of reduction layers. N-body provides a body snapshot for each time step. This
separation is why changing from 3D to 2D affects only the grid projection:
the arrays, frames, and outputs stay fixed. Likewise, a hover readout is a
view into the current frame and does not change the calculation.

### The six algorithm examples

#### Matrix multiply (GEMM)

The example computes `C = A × B` for small square matrices. The selected tile
size determines how many rows and columns each conceptual block handles. A
block loads matching tiles of A and B, reuses those values to accumulate
partial dot products for its C tile, then writes the completed outputs. The
simulation makes the K dimension explicit: if the full product needs more
than one pair of input tiles, it loads the next pair and continues the
accumulation.

The comparison bar contrasts untiled global reads (`2 × n³`) with the model's
tiled count (`2 × n³ / tile width`). The arithmetic remains `2 × n³` FLOPs.
This illustrates reuse; it does not model caches or measured bandwidth. The
GPU-internals plan follows the expert strategy at a larger conceptual scale:
64 × 64 output tiles, 16-wide K tiles, shared-memory input tiles, and private
register accumulators.

**How to inspect the trace.** The supported matrix sizes are 4, 8 and 16,
while tile widths are 2, 4 and 8; a width larger than the matrix is disabled.
For these choices, the tile widths divide the matrix dimensions, so Algorithm
mode can concentrate on reuse without also handling a partial edge tile.
For each output tile, look for the repeated cycle: load A and B tiles,
accumulate a set of products, then write the tile. The output grid reveals
that a tile is initially pending, becomes a partial sum as K tiles are
accumulated, and is complete after the store frame. Input values are
deterministic small integers, which makes the displayed equation verifiable
with a calculator.

The simplified tile count assumes a block loads each A/B input pair once for
its output tile and reuses the loaded values. It is an educational count, not
a byte-accurate profiler result. It does not include shared-memory bank
behavior, register pressure, occupancy, launch overhead or imperfect memory
transactions. The expert CUDA plan is a separate mapping: each CUDA thread
owns a 4 × 4 register tile, while the block as a whole produces a 64 × 64
output tile. That distinction explains why the tiny Algorithm tile setting
should not be interpreted as a literal configuration of the expert kernel.

#### Vector triad

Triad computes `a[i] = b[i] + 3 × c[i]`. Each simulated thread handles one
index in its block: read adjacent values from B and C, multiply C by the
scalar, add B, and write its own A element. Neighboring lanes access
neighboring indices, which illustrates coalesced memory access. The settings
change vector length and threads per block. The comparison counts batches,
and the metrics include bytes moved and FLOPs; moving data is the main cost for
this low-arithmetic-intensity operation.

The GPU-internals view models the expert CUDA kernel's vectorized `float4`
loads and grid-stride loop. One lane represents four scalar elements there,
whereas Algorithm mode uses one scalar per thread to keep individual values
readable. The **Edge case** input includes a partial final vector segment so
some lanes have no work on a later pass.

**What the counts mean.** The sizes are 16, 32 and 64 elements; the available
block widths are 4, 8 and 16. The displayed number of blocks is `n / width`
for these evenly divisible examples. The byte count assumes four bytes per
float and exactly two reads plus one write for every element, or `12 × n`
bytes. The arithmetic count is two floating-point operations per element:
one multiply and one addition. Those counts explain why Triad is commonly
described as bandwidth-oriented. The simulator does not convert them into a
bandwidth rate because it has no measured execution time.

At the GPU-internals level the vector shape changes. A lane handles a
`float4`, or four neighboring scalar values, and the grid-stride loop can make
a lane process another vector on a later pass. In the aligned plan the vector
array contains two grid strides' worth of items. In the edge plan it ends part
way into the second stride, so some lanes are active in the first pass and
inactive in the later one. Watch the lane mask in the inspector rather than
assuming every block has useful work in every phase. This is a convenient
place to discuss coalescing versus vectorization: adjacent lanes access
adjacent `float4` positions, while each lane handles the four components
inside its own vector.

#### Dot product

Dot product computes `sum(x[i] × y[i])`. First, lanes multiply corresponding
elements. Then neighboring partial sums combine in a tree: each level halves
the number of values until one remains. The tree reduces the number of
dependent addition stages compared with a serial sum, while still performing
the same number of additions. The visual tree highlights the active level and
shows each pairwise equation.

The expert CUDA mapping uses two stages. Each block accumulates products,
reduces within its warps using shuffle operations, and publishes one partial
sum per block. A second single-block launch reduces those block totals. This
avoids every thread contending to update one global result with an atomic
operation. The GPU-internals inspector can show active lanes, shuffle partners,
warp partials, the block barrier and the final launch. Its displayed step
sequence is schematic and not a cycle count.

**Reading the tree.** The examples use 8, 16 or 32 values, all powers of two.
The top row shows the individual products. Each subsequent row contains half
as many nodes as the row above it; every node combines two adjacent partial
sums. Hovering a node displays the two inputs and their sum. The shaded
groups indicate the selected threads-per-block setting, but the tree remains
an arithmetic illustration rather than a full rendering of each CUDA block.
The reported addition-level count is `log₂(n)`, while the total addition
count remains `n - 1`. A reduction improves the depth of the dependency chain;
it does not eliminate the additions needed to combine all values.

There are two distinct levels of parallel reduction in the GPU mapping. First,
each warp uses shuffle-down operations to exchange registers directly between
lanes. A warp leader writes its subtotal to one of eight shared-memory slots.
After a block barrier, warp 0 reads those slots, supplies zero for unused
lanes, and reduces them. Thread 0 writes the block result. The second launch
performs a similar tree over the block results. This structure provides
concrete points to inspect: the selected shuffle offset, the partner lane,
the shared partial array, the barrier and the single final store. The number
of blocks and input length in GPU internals are much larger than in Algorithm
mode so the mapping's grid-stride work and second launch are visible.

#### 2D stencil

The 2D stencil performs one Jacobi sweep. An interior output is the average of
its north, south, east and west input neighbors; boundary cells are copied
unchanged. The input and output are separate grids so one thread cannot
overwrite a value another thread still needs to read.

Algorithm mode divides the grid into tiles. For each tile, the block reads its
interior cells plus a one-cell halo of neighboring inputs. It then computes
each output and marks the outer grid boundary as a copy. The comparison
counts direct neighbor reads versus input cells loaded for tiled work. The
GPU-internals plan mirrors the expert shape: a 32 × 8 block, four output rows
per thread and a 34 × 34 shared tile, including the halo. A barrier separates
loading from reading neighbors.

**Understanding halos and boundaries.** The Algorithm sizes are square grids
of 4 × 4, 8 × 8 and 16 × 16, with tile widths 2, 4 and 8 when the width fits.
Each tile marks its own output cells separately from the additional input
cells needed to compute neighboring outputs. Purple halo cells belong to the
neighboring region; they are read but are not outputs of the selected tile.
At the outer grid edge, the halo is clipped because no cells exist beyond the
matrix. The global boundary rule is different from the tile boundary rule:
an output on the edge of the whole matrix is copied, while an output on an
internal tile edge is still calculated from its four neighbors.

For an `n × n` input, the number of interior outputs is `(n - 2)²`; the rest
are boundary copies. The Direct bar counts four neighbor reads per interior
output and one input read for each copied boundary cell. The With halo bar
counts the input cells loaded by the tiles, including overlap where different
tiles need the same neighbor. These are counts of the example's access plan,
not guaranteed DRAM transactions. In the larger GPU plan, each 32 × 8 block
computes four rows per thread. The shared tile is 34 × 34 because a one-cell
border surrounds the 32 × 32 output region. Invalid input locations in an
edge case are zero-padded, and output guards prevent padded cells from being
stored.

#### Sparse matrix-vector multiply (SpMV)

SpMV computes `y = A × x` when A is stored in compressed sparse row (CSR)
form. Each row contains only its nonzero values and column indices, and row
lengths vary. A lane handles one nonzero product at a time: load the stored
value, gather the corresponding element of x using the column index, and
accumulate a partial row sum. The group's lanes then reduce their partials,
and its leader writes one y value.

The example visualizes the sparse matrix's original column positions but
visits only stored entries. The **Lanes per row** setting changes how many
lanes cooperate on each row. Wider groups can process long rows in fewer
rounds, but may leave lanes idle on short rows. Metrics expose nonzero count,
gather rounds and active lane slots so this load-balance trade-off is visible.
The GPU-internals plan uses eight lanes per row, matching the expert's
sub-warp mapping for the chosen row lengths.

**Why row length matters.** The small matrix sizes are 4, 8 and 16; lanes per
row can be 1, 2 or 4, subject to the selected size. Each row has a
deterministic, varying number of entries. The matrix drawing shows those
entries in their original columns and leaves unoccupied locations empty, but
the calculation iterates only through each row's stored column list. Each
nonzero contributes `A[r,c] × x[c]`. In other words, the operation gathers
from x using an index rather than streaming through a dense row of zeros.

The longest row determines the number of rounds for the selected group width.
Shorter rows have inactive lanes in later rounds. The Active lane slots
percentage is useful for discussing utilization: it compares actual
nonzero work with the total lane slots offered across the rounds. It is not a
GPU occupancy metric. A single lane per row minimizes unused lanes on short
rows but processes long rows serially; a wider group offers more parallel
products but can waste slots when row lengths are irregular. This controlled
example uses tiny dimensions for legibility. The GPU plan instead has 128 or
173 rows and a fixed eight-lane subgroup per row. Its row lengths repeat a
short pattern, so the inspector can demonstrate one extra gather pass for
longer rows, masked lanes for shorter rows and the first lane's store.

#### N-body

The N-body example performs a softened all-pairs gravity step. Each target
body gathers contributions from every source body, sums x/y/z acceleration,
updates velocity, then updates position using the new velocity (semi-implicit
Euler). A small softening constant prevents the inverse-distance calculation
from becoming singular when bodies are close. The example uses deterministic
positions and masses, and draws force lines for body 0.

Algorithm mode advances through 48 small steps so the orbit and recent trails
are easy to see. Its comparison contrasts repeated source-position reads
(`n²` per step in the simplified count) with reading each source once into a
shared tile (`n` source reads in that comparison). This count omits cache
effects and other hardware costs. In GPU internals, one thread owns each
target, blocks cooperatively load source positions in 256-body tiles, and
threads accumulate force components before updating valid targets. Padded
threads still participate in cooperative tile loading and barriers.

**Numerical and scaling details.** Initial positions are generated
deterministically from each body's index, an angle and a radius; initial
velocities are tangential to that arrangement. Masses follow a small repeating
pattern scaled by the number of bodies. For a target and source, the model
forms the displacement vector, computes a softened squared distance by adding
`0.01`, and scales the displacement by source mass divided by that distance
raised to `1.5`. The three scaled components are accumulated as acceleration.
For each step, every body's acceleration is calculated from the same
previous-position snapshot. The model then computes the new velocity and
uses that new velocity to advance the position. This is a semi-implicit Euler
update, not an exact gravitational orbit solver.

The body-count choices are 8, 16 and 32; independently, `dt` can be set to
0.005, 0.01 or 0.02. Each example runs 48 steps. Reducing the time step
generally makes each integration increment smaller, while increasing the
body count increases the all-pairs interaction work quadratically. The metric
`20 × n²` FLOPs per step is a deliberately simplified estimate; actual
floating-point instruction counts depend on the expression, compiler and
implementation.
The comparison's `n²` versus `n` source-read bars illustrate reuse within one
shared tile, not a complete count across every block or cache level. In
GPU internals, inspect the final tile in the edge case: threads whose target
index is beyond the body count still help load source slots, with padding
given zero mass so it contributes no force. They skip target integration and
output stores.

## GPU internals view

GPU internals focuses on the execution structure of the repository's expert
CUDA mappings. A hierarchy selector switches among **GPU**, **Block**, **Warp**
and **Thread** views. Click an SM, warp or lane in the diagram to drill down;
the inspector also has Block, Warp and Lane selectors. Drag to rotate the
schematic die. Use the arrow keys while the diagram is focused, **Home** to
reset the camera, and **Focus mode** to enlarge the workspace.

The **Aligned / Edge case** buttons select two input shapes. Edge cases expose
masked lanes, boundary checks and partial work. The teal kernel shortcut jumps
to a curated example, such as a Dot product shuffle or a Triad grid-stride
pass. The inspector explains the selected operation, thread index, lane mask
and data/address role.

### The hierarchy diagrams

The hierarchy controls are not just camera zoom levels. Each control changes
what entity the canvas draws and which entities can be selected.

- **GPU** presents the four-SM teaching device. Each SM is labeled and colored
  according to the block and warps occupying it at the current schedule step.
  Active memory and output paths are drawn schematically. Selecting an active
  SM moves to the Block level and chooses that SM's current block.
- **Block** expands one block into eight warp rows. A row is colored by its
  state, and its 32 lane cells show which lanes participate in the current
  operation. Select a warp to move to the Warp level.
- **Warp** places the 32 lanes in a two-dimensional layout. For shuffle
  operations, arrows show which lane supplies another lane's register. For
  ordinary loads and stores, paths indicate data movement direction. Lane
  numbers remain identifiers, not physical coordinates on an actual chip.
- **Thread** opens a kernel-specific work diagram for the selected lane. For
  example, GEMM shows a thread's four A values, four B values and private
  accumulators; SpMV shows one subgroup lane's sparse entry; N-body shows a
  target and a tile of possible sources. This view explains data ownership
  and paths, not a literal register-file layout.

The die renderer uses an orthographic 3D projection on a canvas, so it works
without WebGL. Rotation changes the projected position of the same schematic
objects. The chip outline, interposer, contact pads, issue units, storage
tiles, arrows and connecting traces are explanatory artwork. They do not
reconstruct the floorplan of a particular GPU. On small screens, labels may
be abbreviated or placed to the side to remain readable.

The inspector is synchronized with the selected block, warp and lane. Its
three dropdowns allow direct selection even when a small graphical element is
hard to click. The 32-lane strip is useful for comparing lane activity within
one warp; the eight-warp strip shows activity across the block. The selected
lane's `threadIdx` field is derived from its warp and lane, except for the
2D stencil's two-dimensional thread coordinates. The address and detail
fields are generated from the current kernel plan and operation. If a lane is
masked for that phase, its instruction is skipped even though another lane in
the same warp may still do useful work.

### Reading a kernel plan

Each kernel plan has a grid shape, a block shape, an approximate shared-memory
amount, a label and an ordered phase list. The phase list is the teaching
script used by the scheduler. A phase describes an operation category
(load, compute, shuffle, shared-memory publication, barrier or store), a
short name, explanatory text, a data-flow label and a predicate that selects
participating lanes. The plan may also provide a lane-inspection function
that maps the selected block, thread and phase to an example index or address.

This is a mapping of the repository's CUDA strategy into a readable trace,
not a disassembly. Repeated instructions and arithmetic loops are compressed
into grouped operations. For example, a GEMM compute phase represents
multiple multiply-adds and not one arithmetic instruction. Inactive lane
predicates let one operation show partial work without creating a separate
trace for every scalar. Barriers remain explicit because their cross-warp
dependency is central to understanding shared-memory reuse. The grouped
operations are therefore selected for explanation, not to predict instruction
throughput.

The launch panel's shared-memory value is also specific to the teaching plan.
Examples include 8,448 bytes for GEMM, 4,624 bytes for the stencil tile,
32 bytes for Dot's eight partial sums, and 4,096 bytes for one N-body
source tile. Triad and SpMV show zero bytes in this mapping because their
described strategy does not require block shared memory. These figures help
compare design choices, but they do not include compiler padding, other
allocations or device-specific resource allocation rules.

### Grid dispatch and warp schedule

The **Grid dispatch** panel lists blocks as queued, resident or finished. Pick
a block to view it on its assigned SM; queued or completed blocks jump to a
representative step. The **Warp schedule** panel shows each warp's state over
logical steps. Select a cell to move the timeline to that operation.

The inspector distinguishes:

- **Issuing:** this warp was selected by its scheduler for the current
  operation.
- **Ready:** it can run, but its scheduler may choose another ready warp.
- **Waiting:** it is waiting for a modeled memory delay or for all warps in its
  block to reach a barrier.
- **Done:** this warp has no more operations in the block.
- **Masked:** the selected lane has no work for this operation.

**Follow issue** tracks an issuing warp for the selected scheduler. Turn it
off to pin a warp and inspect its stalls, barriers and completion. The
launch-information panel reports the plan's grid, block shape, shared-memory
estimate, and currently issuing warps and lanes.

### How the schedule is constructed

The simulator uses a reduced device with four SMs. Each shown block has 256
threads, arranged as eight warps of 32 lanes. Four schedulers per SM each
alternate between two resident warps. A kernel plan describes phases such as
loads, computation, shuffles, barriers and stores, plus an active-lane
predicate for each operation. The scheduler processes one ready warp per
scheduler at each logical step. A load adds a fixed illustrative wait; a
block barrier holds a warp until all eight warps reach the same barrier.

The Dot product plan includes a second final-kernel launch after the first
grid's block partials are complete. Blocks are assigned to the four displayed
SMs in a deterministic order, and the same inputs produce the same trace.
These rules make the execution inspectable; they are not a model of any
specific GPU's exact issue order or latency.

### More precisely: what a schedule step shows

For each block, the scheduler first constructs a short program for every warp
by evaluating the phase's active-lane predicate for the warp's 32 lanes.
Phases with no active lanes in that warp are omitted. Each of the four
schedulers is associated with two of the eight warps. At a logical step, it
tries its preferred warp; if that warp is not ready, it tries its paired warp.
If neither can issue, that scheduler contributes no issuing warp for that
step. A scheduler issues at most one warp in a step, so up to four of the
block's eight warps can be marked **Issuing** together.

When a load phase issues, the warp receives a fixed resume step in the model.
During the intervening steps it is marked **Waiting** for memory. This gives
the paired warp a chance to issue and makes latency hiding visible. The
resume offset is a convenient visualization parameter, not a measured
latency in nanoseconds or cycles. The model does not distinguish cache hits
from misses or calculate a memory transaction.

When a warp issues a barrier phase, it remains waiting until every warp in
that block has reached that same barrier. The simulator then releases them
together. This illustrates why all threads in a block must participate in
the same barrier correctly, and why a thread that has no output may still
need to reach a barrier used by its block. In the stencil and N-body edge
examples, invalid output lanes are guarded from stores but cannot simply be
removed from cooperative tile loading or a block-wide barrier.

The schedule is reproducible and intentionally conservative in what it
claims. It computes a sequence for each block, then appends blocks assigned
to the same displayed SM on that SM's timeline. That arrangement makes
queued, resident and finished states easy to visualize. It does not model
multiple resident blocks competing for registers, shared memory and schedulers
on one real SM. Independent real blocks can overlap in more complex ways.
Likewise, an actual GPU can select a different ready warp, overlap memory and
arithmetic, use caches, and execute instructions with latencies not shown
here.

The timeline panel shows one selected block's eight warp rows. Read down a
column to see which warps are issuing, ready, waiting or complete at that
logical step. Read across one row to follow a single warp. The `S` label
beside each warp identifies its paired scheduler (`W0` and `W4` share
Scheduler 0, `W1` and `W5` share Scheduler 1, and so on). Selecting a cell
seeks playback to its step, disables **Follow issue**, and pins the row so it
does not jump to another warp.

At the final timeline position, all blocks are shown complete. The last
displayed row may retain the last operation as context, but its state is
**Done** and its participating-lane count is zero. For Dot, the final launch
is represented as another block after the first grid completes. Its label is
**Final**, and it runs on displayed SM 0 in this simplified trace.

### Aligned and edge-case shapes

The two GPU-internals inputs are chosen to make different implementation
details visible:

| Kernel | Aligned shape | Edge shape | What the edge case highlights |
| --- | --- | --- | --- |
| GEMM | 128 × 128 | 158 × 158 | A 64 × 64 output grid changes from 2 × 2 blocks to 3 × 3; final stores need bounds checks and padded input slots use zero. |
| Triad | Two grid strides of `float4` elements | One grid stride plus a partial second stride | Some lanes skip the second vectorized pass. |
| Dot | Two grid strides of input pairs | One grid stride plus a partial second stride | The last block has lanes with no second pair, while all lanes still join the reduction. |
| 2D stencil | 64 × 64 | 77 × 77 | A 32 × 32 output grid has partial blocks, invalid input padding and masked output stores. |
| SpMV | 128 rows | 173 rows | The last 32-row block has groups outside the matrix; row lengths also leave lanes idle. |
| N-body | 1,024 bodies | 1,085 bodies | The last 256-thread block contains padded targets, which must not be integrated or stored. |

These shapes are not intended to represent every difficult dimension. They
are examples selected to expose common correctness conditions: grid
ceil-division, bounds guards, padding, lane masks, irregular row lengths and
work that spans more than one grid stride. An aligned shape can make a
mapping easier to see; an edge shape helps explain why production kernels
need guards. Neither view by itself establishes that every possible input
size has been tested.

The Edge case button resets the schedule to its beginning and clears the
selected SM, warp and lane so the new trace starts in a consistent state. The
kernel shortcut may choose an edge input automatically when the example
depends on one, such as Triad's partial grid-stride pass or N-body's padded
target. The shortcut seeks to an operation already present in the selected
trace; it does not introduce a separate hard-coded frame unrelated to the
schedule.

## Shared measured-performance card

The bottom of either simulator mode may show **Measured performance**. It
compares a matching expert CUDA timing with the median of correct plain-prompt
AI CUDA timings for the selected kernel, GPU and size. If there is no matching
record, the card says so. This panel reads saved or loaded benchmark data; it
does not time the animation. Changing tile size, input shape, playback rate or
mode never changes the recorded measurements.

### How to interpret the comparison and counters

The **Execution metrics** card in Algorithm mode summarizes the complete
example, not just the current frame. The GEMM counters include conceptual
blocks, threads per block, a global-read estimate and FLOPs. Triad reports
blocks, threads, bytes moved and FLOPs. Dot reports first-pass blocks,
threads, reduction levels and additions. Stencil reports blocks, threads,
estimated input reads and interior cells. SpMV reports nonzeros, lanes per
row, rounds for the longest row and active lane slots. N-body reports target
threads, pair interactions per step, 48 time steps and simplified FLOPs per
step. Changing settings recomputes these values from the new example.

The comparison bars use different units for different methods. GEMM,
stencil and N-body compare logical read counts. Triad compares a serial
one-element-at-a-time grouping with batches. Dot compares dependency levels,
not total additions. SpMV compares the number of gathers needed for a longest
row, not the time for the whole matrix. Do not compare bar lengths across
kernels, or read a bar as a speedup percentage. Each comparison is designed
to isolate one algorithmic idea, and the card explicitly notes that caching
and scheduling are excluded.

Measured Performance has a separate data path. It looks for a correct expert
CUDA record for the selected kernel, preferring the medium size when one is
available and otherwise using a suitable available record. The baseline is
the median of matching expert records for that GPU and size. It then finds
plain-style AI CUDA records for the same kernel, GPU and size and uses the
median of correct samples. If a matching baseline is absent, it asks for
matching expert timings; if the baseline exists but there are no AI rows or
no correct AI run, it reports that distinction. This prevents an incorrect
or unrelated benchmark attempt from being displayed as a successful timing.

The measured card is linked to the benchmark-data view so the user can
inspect the source records. It is not a performance result for the currently
selected small numerical input. GPU-internals **Aligned / Edge case** also
does not change which saved benchmark size is chosen. It only changes the
illustrative schedule. For a defensible performance conclusion, use the
benchmark tabs and their recorded conditions; use the Simulator to explain
possible reasons an implementation behaves differently.

## Suggested classroom investigations

The simulator can support short, controlled discussions without presenting
its animations as hardware measurements:

1. **Reuse:** In GEMM, hold the matrix size constant and increase tile width.
   Ask which values are reused and which resource counts grow. Confirm that
   the output matrix is unchanged and that the read-count estimate changes.
2. **Memory access:** In Triad, track two adjacent lanes and their indices.
   Discuss why contiguous addresses are easier to combine into memory
   transactions than unrelated addresses. Then ask how `float4` changes the
   amount of work represented by one lane.
3. **Reduction depth:** Compare a serial sum with Dot's tree. Count additions
   separately from dependent levels. Explain why reducing depth does not
   mean fewer total terms are processed.
4. **Halo overhead:** In the stencil, select a small tile and count interior
   and halo cells. Discuss how overlapping halos add input work, while shared
   values can avoid repeated global loads. Distinguish a tile border from the
   boundary of the whole grid.
5. **Irregular work:** In SpMV, compare lane groups with row lengths. Ask
   whether widening a group helps every row equally. Use the active lane
   percentage to talk about utilization, while emphasizing that it is not
   occupancy.
6. **Quadratic interactions:** In N-body, double the number of bodies and
   estimate how the pair count changes. Then explain how shared source tiles
   reduce repeated source fetches without removing the all-pairs arithmetic.
7. **Latency hiding and synchronization:** In GPU internals, pin one warp,
   follow it to a load wait, and look at the paired warp. Then follow a block
   barrier to see why some warps cannot proceed until the others arrive.

For each investigation, change one setting at a time, replay from the first
frame, and record the formula or count being compared. State explicitly
whether the claim is about output correctness, algorithmic work,
parallelization structure or measured performance. The first three can be
explored in these views; the last requires actual benchmark data and matching
hardware conditions.

## Important limitations

- Algorithm examples use small, deterministic JavaScript inputs, not the
  benchmark's large GPU arrays.
- A frame is a pedagogical operation boundary. The playback rate and step
  count do not represent GPU cycles or speedup.
- The GPU-internals layout, one-resident-block-per-SM view, scheduler choices,
  memory delay and compressed instruction groups are simplified. Real GPUs
  can keep multiple blocks on an SM and schedule warps differently.
- The visual 3D die is a schematic coordinate system, not a physical chip
  floorplan or a claim about register and memory placement.
- Use **Code** to read the checked-in reference and expert implementations,
  **T4 results** or **AI results** for recorded timings, and **Roofline** for
  theoretical throughput limits. See the [Code tab guide](CODE_TAB_README.md)
  and [Roofline tab guide](ROOFLINE_TAB_README.md) for those views.
