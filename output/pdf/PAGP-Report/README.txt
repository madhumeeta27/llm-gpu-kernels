GPU Kernel Simulation and Performance Analysis of AI-Generated Code
RV College of Engineering, Bengaluru
Parallel Algorithms and GPU Programming | 7th semester | 2026-2027

Building the report
-------------------
Upload the ZIP as a new project in Overleaf and select pdfLaTeX.
Choose main.tex for the three-student report or
PAGP-CS372IA-Paneesh-Y-Gowda.tex for the individual report.
The source uses the standard report class,
graphicx, color and amsmath. A current LaTeX installation is recommended.

For a local build, extract all files together. In the folder containing
main.tex run each line in sequence.

    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex

The third pass updates the Roman page references after the two-page
contents list has been built. The resulting file is main.pdf.
For the individual report, replace main.tex in all three commands
with PAGP-CS372IA-Paneesh-Y-Gowda.tex. The PDF has the same base name.
Keep the figures directory beside both source files. All images are included.
No shell escape, network connection or separate bibliography tool is needed.

Editing
-------
The guide, HOD, semester, academic year, students and registration numbers
are defined at the start of each .tex file. The cover title uses three lines.
The chapter dividers and front pages follow the supplied college format.
Manual page breaks keep the discussion with the matching figures and tables.
Recheck the page layout when adding material.

Evidence
--------
The college masthead and seal come from the supplied format sample.
The project diagrams describe the repository's evaluation workflow.
The GPU views use the project's lab/gpu rendering and scheduling modules.
The graphics figure uses presentation/graphics.js. These illustrations
represent selected teaching states and do not measure hardware cycles.

The large-input table uses frontend/src/data/t4_expert.csv from the
Kaggle T4 archive dated 17 December 2026. The comparison of generated
programs and the speed plot use frontend/src/data/run/expert.csv,
results.jsonl and gen.json from the quick-qwen7b pilot.
The formal certification and declaration are unsigned. Leave the viva
and signature spaces for the college and the named signatories.
