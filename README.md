# Cholesky Simulator

## Detailed Project Plan, Technical Specification, and Team Roadmap

> **Course:** Numerical Algorithms / Numerical Analysis\
> **Project type:** Python educational simulator and numerical study\
> **Team:** 3 students\
> **Repository:** `cholesky-simulator`\
> **Status:** Planning / initial development

------------------------------------------------------------------------

## 1. Project Overview

The **Cholesky Simulator** is a Python application designed to explain,
implement, simulate, and evaluate the Cholesky decomposition method for
solving systems of linear equations.

Given a linear system

\[ Ax=b, \]

where (A) is a real, symmetric, positive-definite matrix, Cholesky
decomposition factors the matrix as

\[ A=LL\^T, \]

where (L) is a lower-triangular matrix with positive diagonal entries
and (L\^T) is its transpose.

The original system is then solved in two stages:

\[ Ly=b,`\qquad `{=tex}L\^Tx=y. \]

The project is not intended to be just a function that calls a
ready-made numerical library. The team will implement the algorithm from
scratch, expose its intermediate calculations, and build an interactive
simulation that helps users understand how the method works.

The application will also provide numerical verification and experiments
to study accuracy, residuals, and computational cost.

## 2. Project Goals

### Main goals

-   Explain the mathematical basis and conditions of Cholesky
    decomposition.
-   Implement the factorization algorithm from scratch in Python.
-   Implement forward and backward substitution to solve the linear
    system.
-   Validate matrix inputs and handle unsuitable matrices gracefully.
-   Display the algorithm's intermediate steps in a comprehensible way.
-   Verify the factorization and the final solution numerically.
-   Compare the custom implementation with a trusted library
    implementation.
-   Study the algorithm's numerical accuracy and execution time for
    different inputs.

### Learning goals

By completing the project, the team should be able to:

-   Explain why Cholesky requires a symmetric positive-definite matrix.
-   Derive the formulas for the entries of the lower-triangular factor.
-   Trace the algorithm on a small matrix by hand.
-   Explain forward and backward substitution.
-   Distinguish factorization error from solution residual.
-   Interpret numerical results and limitations.
-   Organize a collaborative Python project using Git and GitHub.

## 3. Scope and Deliverables

### Required features (MVP)

1.  Matrix and vector input.
2.  Matrix validation.
3.  Custom Cholesky implementation.
4.  Forward substitution.
5.  Backward substitution.
6.  Step-by-step factorization trace.
7.  Display of matrices (A), (L), and (L\^T).
8.  Reconstruction (LL\^T) and factorization error.
9.  Final solution (x) and residual (b-Ax).
10. Comparison with NumPy's reference result.
11. A basic interactive interface.
12. Automated tests and project report.

### Optional features (only after the MVP works)

-   Generate random symmetric positive-definite matrices of configurable
    size.
-   Pause, resume, next-step, and previous-step controls.
-   Visual highlighting of the matrix entry being calculated.
-   Heatmaps for (A), (L), and (LL\^T).
-   Compare Cholesky with Gaussian elimination with pivoting.
-   Execution-time plots for increasing matrix sizes.
-   Study the effect of conditioning on numerical error.
-   Export simulation results to CSV or a report.
-   French and English interface/documentation.

**Important:** Do not start optional features until the algorithm,
solver, trace, and tests are working correctly.

## 4. Mathematical Background

### 4.1 Linear system

We want to solve

\[ Ax=b, \]

where:

-   (A`\in`{=tex}`\mathbb{R}`{=tex}\^{n`\times `{=tex}n}) is the
    coefficient matrix.
-   (x`\in`{=tex}`\mathbb{R}`{=tex}\^{n}) is the unknown vector.
-   (b`\in`{=tex}`\mathbb{R}`{=tex}\^{n}) is the right-hand-side vector.

### 4.2 Conditions for Cholesky

The matrix (A) must be:

1.  **Square:** same number of rows and columns.
2.  **Symmetric:** (A=A\^T), within a chosen floating-point tolerance.
3.  **Positive definite:** for every nonzero vector (z), (z\^TAz\>0).

Positive definiteness can be checked using a reliable numerical
procedure, such as attempting Cholesky factorization and verifying that
all required pivots are positive. Do not rely only on checking diagonal
entries: a positive diagonal alone does not guarantee positive
definiteness.

### 4.3 Factorization formulas

We seek a lower-triangular matrix (L) satisfying

\[ A=LL\^T. \]

For diagonal entries:

\[ L\_{ii}=`\sqrt{A_{ii}-\sum_{k=1}^{i-1}L_{ik}^2}`{=tex}. \]

For entries below the diagonal, (i\>j):

\[ L\_{ij}= `\frac{A_{ij}-\sum_{k=1}^{j-1}L_{ik}L_{jk}}{L_{jj}}`{=tex}.
\]

Entries above the diagonal are zero.

Use zero-based Python indices in the implementation. Document how the
mathematical indices map to Python indices.

### 4.4 Solving the system

After factorization:

\[ Ly=b \]

is solved using forward substitution.

Then:

\[ L\^Tx=y \]

is solved using backward substitution.

Do not use `numpy.linalg.solve` inside the custom solver. It may be used
in the testing and comparison modules as an independent reference.

### 4.5 Numerical verification

Factorization reconstruction error:

\[ E_f=\|A-LL\^T\|\_F. \]

Relative reconstruction error (with safe handling when the denominator
is zero):

\[ E\_{f,`\mathrm{rel}`{=tex}}= `\frac{\|A-LL^T\|_F}{\|A\|_F}`{=tex}. \]

Solution residual:

\[ r=b-Ax. \]

Residual norm:

\[ E_s=\|b-Ax\|\_2. \]

Relative residual:

\[ E\_{s,`\mathrm{rel}`{=tex}}= `\frac{\|b-Ax\|_2}{\|b\|_2}`{=tex}, \]

with an explicit convention for (b=0).

Also compare the computed solution against a reference solution when
appropriate:

\[ E_x=\|x-x\_{`\mathrm{ref}`{=tex}}\|\_2. \]

Explain in the report that a small residual does not necessarily imply a
small solution error for an ill-conditioned system.

## 5. Algorithm and Software Design

The project should be divided into independent modules.

### `src/validation.py`

Responsibilities:

-   Check that (A) is two-dimensional and square.
-   Check that (b) has the correct dimension.
-   Check that entries are finite (no NaN or infinity).
-   Check symmetry within a documented tolerance.
-   Check positive definiteness using a robust method.
-   Return helpful validation messages.
-   Avoid silently changing the user's matrix.

Suggested functions:

``` python
validate_matrix(A, symmetry_tol=1e-10)
validate_system(A, b, symmetry_tol=1e-10)
```

### `src/cholesky.py`

Responsibilities:

-   Implement Cholesky factorization from scratch.
-   Return the lower-triangular matrix (L).
-   Optionally record every calculation for the simulation.
-   Detect a non-positive pivot and raise a meaningful exception.
-   Keep the mathematical implementation independent of the UI.

Suggested functions:

``` python
cholesky(A)
cholesky_with_trace(A)
```

Suggested trace record fields:

-   step number
-   row index
-   column index
-   whether the entry is diagonal
-   formula or calculation description
-   partial sum
-   value before square root or division
-   final computed entry
-   snapshot of the current matrix, if useful

Avoid storing a full matrix snapshot for every step unless needed; it
can consume a lot of memory for large matrices.

### `src/solver.py`

Responsibilities:

-   Implement forward substitution for (Ly=b).
-   Implement backward substitution for (L\^Tx=y).
-   Check dimensions and zero/invalid diagonal values.
-   Return the solution vector.

Suggested functions:

``` python
forward_substitution(L, b)
backward_substitution(U, y)
solve_cholesky(A, b)
```

### `src/simulation.py`

Responsibilities:

-   Manage algorithm steps and trace records.
-   Provide a clear sequence of calculations to the interface.
-   Support viewing a step or all steps.
-   Keep simulation state separate from the interface.
-   Make the trace reproducible for the same input.

### `src/analysis.py`

Responsibilities:

-   Reconstruct (LL\^T).
-   Calculate factorization error and residuals.
-   Compare results with NumPy.
-   Run experiments over matrix sizes.
-   Measure execution time fairly.
-   Collect results for plotting.

Suggested functions:

``` python
reconstruction_error(A, L)
compute_residual(A, x, b)
compare_with_numpy(A, b, x_custom)
run_benchmark(matrix_sizes, repetitions=...)
```

### `ui/` or `app.py`

Responsibilities:

-   Accept matrix/vector input.
-   Allow a sample matrix to be loaded.
-   Show validation results.
-   Start the simulation.
-   Display matrices, trace, solution, and error metrics.
-   Present graphs and comparison results.

Recommended framework: **Streamlit**, because it allows an interactive
Python interface without requiring a separate frontend.

### `main.py`

The entry point for running the project. Keep it simple; avoid placing
the algorithm or UI logic directly in this file if the project uses
Streamlit's own entry point.

## 6. Recommended Repository Structure

``` text
cholesky-simulator/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── app.py
├── main.py
│
├── src/
│   ├── __init__.py
│   ├── validation.py
│   ├── cholesky.py
│   ├── solver.py
│   ├── simulation.py
│   └── analysis.py
│
├── tests/
│   ├── __init__.py
│   ├── test_validation.py
│   ├── test_cholesky.py
│   ├── test_solver.py
│   └── test_analysis.py
│
├── docs/
│   ├── mathematical_background.md
│   ├── algorithm.md
│   ├── architecture.md
│   └── experiments.md
│
├── report/
│   └── report-outline.md
│
└── assets/
    └── screenshots/
```

## 7. Team Organization

The project has three main workstreams. Each person owns a module but
should review and understand the other modules as well.

### Member 1 --- Algorithm and Solver

**Main responsibility:** numerical core.

Tasks:

-   [ ] Review and summarize the mathematical derivation.
-   [ ] Implement Cholesky decomposition from scratch.
-   [ ] Implement forward substitution.
-   [ ] Implement backward substitution.
-   [ ] Handle invalid pivots and unsuitable matrices.
-   [ ] Write unit tests for factorization and solving.
-   [ ] Document the algorithm and its complexity.
-   [ ] Review the integration with the simulation module.

Deliverables:

-   `src/cholesky.py`
-   `src/solver.py`
-   `tests/test_cholesky.py`
-   `docs/algorithm.md`

### Member 2 --- Simulation and Interface

**Main responsibility:** make the algorithm understandable and
interactive.

Tasks:

-   [ ] Define a trace format with Member 1.
-   [ ] Build a step-by-step simulation engine.
-   [ ] Design the Streamlit interface.
-   [ ] Add matrix and vector input.
-   [ ] Add sample inputs and random matrix generation.
-   [ ] Display (A), (L), and (L\^T).
-   [ ] Display intermediate calculations and the current step.
-   [ ] Add controls to advance through the trace.
-   [ ] Add basic visual styling and usability improvements.

Deliverables:

-   `src/simulation.py`
-   `app.py`
-   Interface screenshots
-   `docs/architecture.md`

### Member 3 --- Validation, Testing, and Numerical Analysis

**Main responsibility:** correctness and numerical evaluation.

Tasks:

-   [ ] Implement input and matrix validation.
-   [ ] Design test cases for valid and invalid matrices.
-   [ ] Compare the custom factorization with NumPy.
-   [ ] Compare the custom solution with a reference solver.
-   [ ] Calculate reconstruction errors and residuals.
-   [ ] Design matrix-size and conditioning experiments.
-   [ ] Measure execution time over repeated runs.
-   [ ] Plot and interpret numerical results.
-   [ ] Prepare tables and graphs for the report.

Deliverables:

-   `src/validation.py`
-   `src/analysis.py`
-   `tests/test_validation.py`
-   `tests/test_solver.py`
-   `tests/test_analysis.py`
-   `docs/experiments.md`

### Shared responsibilities

All three members should:

-   Agree on function signatures before coding independently.
-   Use the same Python environment and dependency file.
-   Review each other's Pull Requests.
-   Test the integrated application.
-   Contribute to the report and presentation.
-   Be able to explain the full algorithm and the main numerical
    results.

## 8. Development Roadmap

### Phase 0 --- Planning and setup

-   [ ] Create the GitHub repository.
-   [ ] Add the README and project folders.
-   [ ] Invite the two collaborators.
-   [ ] Agree on roles and deliverables.
-   [ ] Create GitHub Issues for the tasks.
-   [ ] Create a Python virtual environment.
-   [ ] Install dependencies.
-   [ ] Agree on function signatures and error handling.

**Exit criterion:** everyone can clone the repository, run the project
environment, and understand the planned module interfaces.

### Phase 1 --- Mathematical prototype

-   [ ] Work through a small (3`\times3`{=tex}) example by hand.
-   [ ] Implement the factorization in a simple local script.
-   [ ] Verify (LL\^T`\approx `{=tex}A).
-   [ ] Review index conventions and formulas.
-   [ ] Add a basic test.

**Exit criterion:** the custom implementation correctly factors a known
SPD matrix and rejects an unsuitable input.

### Phase 2 --- Complete numerical solver

-   [ ] Implement forward substitution.
-   [ ] Implement backward substitution.
-   [ ] Combine the three stages into `solve_cholesky`.
-   [ ] Test against a known solution.
-   [ ] Compare with NumPy's reference solver.
-   [ ] Add edge-case tests.

**Exit criterion:** the application returns a correct solution for a set
of tested SPD systems.

### Phase 3 --- Trace and simulation engine

-   [ ] Define the trace data structure.
-   [ ] Record each diagonal and off-diagonal calculation.
-   [ ] Include the relevant formula and intermediate sum.
-   [ ] Make the trace deterministic.
-   [ ] Expose the trace to the interface.
-   [ ] Test that trace execution and normal execution produce the same
    factor.

**Exit criterion:** users can follow the factorization calculation by
calculation.

### Phase 4 --- Interactive interface

-   [ ] Build the input page.
-   [ ] Add sample matrices and vector input.
-   [ ] Add validation messages.
-   [ ] Display the original matrix.
-   [ ] Display the lower-triangular factor.
-   [ ] Add step controls.
-   [ ] Display the solution.
-   [ ] Display reconstruction and residual errors.
-   [ ] Add helpful error messages and a reset option.

**Exit criterion:** a user who does not need to edit the code can enter
a valid system and follow the entire simulation.

### Phase 5 --- Numerical experiments

-   [ ] Generate SPD matrices for different dimensions.
-   [ ] Test small, medium, and larger matrices.
-   [ ] Compare factorization results with NumPy.
-   [ ] Compare solution results with a reference solver.
-   [ ] Measure execution time over multiple runs.
-   [ ] Calculate reconstruction and residual errors.
-   [ ] Test well-conditioned and more poorly conditioned systems.
-   [ ] Plot results.
-   [ ] Explain trends, limitations, and anomalies.

**Exit criterion:** the team has reproducible experimental results and
can explain them.

### Phase 6 --- Integration and quality

-   [ ] Merge reviewed features into `main`.
-   [ ] Run the complete automated test suite.
-   [ ] Test the app from a clean environment.
-   [ ] Verify setup instructions.
-   [ ] Check the repository for unused or duplicated code.
-   [ ] Review documentation and interface text.
-   [ ] Capture final screenshots.
-   [ ] Tag a release such as `v1.0.0`.

**Exit criterion:** a new user can clone, install, run, and test the
project using the README instructions.

### Phase 7 --- Report and presentation

-   [ ] Write the problem statement and objectives.
-   [ ] Present the mathematical derivation.
-   [ ] Explain the implementation and design.
-   [ ] Include a trace of a small example.
-   [ ] Describe the validation and tests.
-   [ ] Present numerical experiments.
-   [ ] Interpret the graphs and error measurements.
-   [ ] Discuss limitations and possible improvements.
-   [ ] Include screenshots of the application.
-   [ ] Prepare a live demonstration.
-   [ ] Divide presentation speaking parts fairly.

## 9. Test Plan

The team should test both the algorithm and the application.

### Valid matrix tests

-   [ ] A simple (1`\times1`{=tex}) SPD matrix.
-   [ ] A known (2`\times2`{=tex}) SPD matrix.
-   [ ] A known (3`\times3`{=tex}) SPD matrix.
-   [ ] A larger generated SPD matrix.
-   [ ] A matrix with small but valid positive pivots.
-   [ ] Multiple right-hand-side vectors for the solver, if supported.

### Invalid matrix tests

-   [ ] Non-square matrix.
-   [ ] Non-symmetric matrix.
-   [ ] Symmetric but not positive-definite matrix.
-   [ ] Matrix with zero or negative pivot during factorization.
-   [ ] Matrix containing NaN or infinity.
-   [ ] Incorrect vector dimension.
-   [ ] Non-numeric input from the interface.

### Numerical correctness tests

For each valid test matrix, verify:

-   [ ] (L) is lower triangular.
-   [ ] Diagonal entries of (L) are positive.
-   [ ] (LL\^T) reconstructs (A) within tolerance.
-   [ ] The custom solution agrees with the reference solution within an
    appropriate tolerance.
-   [ ] The residual is small relative to the system's scale.
-   [ ] Trace and normal execution return the same factor.

Use floating-point tolerances rather than exact equality. Choose
tolerances based on matrix size, scale, and conditioning, and document
the choice.

## 10. Numerical Experiment Plan

The report should include meaningful experiments rather than arbitrary
timings.

### Experiment A --- Factorization correctness

For several matrix sizes:

-   Generate symmetric positive-definite matrices.
-   Compute the custom factorization.
-   Compare with NumPy's Cholesky factorization.
-   Calculate the reconstruction error.
-   Record the maximum observed error.

### Experiment B --- Solver accuracy

For each test system:

-   Choose a known vector (x\_{`\mathrm{true}`{=tex}}).
-   Generate (b=Ax\_{`\mathrm{true}`{=tex}}).
-   Solve the system using the custom Cholesky solver.
-   Compare (x\_{`\mathrm{computed}`{=tex}}) with
    (x\_{`\mathrm{true}`{=tex}}).
-   Calculate the residual and solution error.

This provides a known answer against which to evaluate the algorithm.

### Experiment C --- Execution time

-   Test a range of matrix sizes.
-   Run each method multiple times.
-   Exclude matrix generation from the timed section.
-   Record median or average execution time and explain which statistic
    is used.
-   Compare the custom implementation with NumPy.
-   Plot time against matrix dimension.

Be careful: NumPy may use optimized compiled code, so a Python
implementation will not necessarily be faster. The experiment should
demonstrate the difference, not promise a performance win.

### Experiment D --- Conditioning and accuracy

-   Generate or select SPD matrices with different condition numbers.
-   Measure factorization error, residual, and solution error.
-   Explain how conditioning affects the accuracy of the computed
    solution.
-   Avoid drawing broad conclusions from only one matrix per condition.

## 11. GitHub Collaboration Workflow

### Branches

Use:

-   `main` --- stable, tested version.
-   `feat/cholesky-algorithm`
-   `feat/solver`
-   `feat/step-simulation`
-   `feat/interface`
-   `feat/numerical-analysis`
-   `test/...` for additional testing work.

### Workflow for each task

1.  Start from the updated `main` branch.
2.  Create a feature branch.
3.  Implement one clear task.
4.  Run relevant tests.
5.  Commit with a descriptive message.
6.  Push the branch.
7.  Open a Pull Request.
8.  Ask another teammate to review it.
9.  Resolve feedback.
10. Merge into `main`.
11. Pull the updated `main` before starting the next task.

Example:

``` bash
git checkout main
git pull origin main
git checkout -b feat/cholesky-algorithm

# Implement the feature and run tests

git add .
git commit -m "Implement Cholesky factorization"
git push -u origin feat/cholesky-algorithm
```

Commit message examples:

-   `feat: implement Cholesky decomposition`
-   `feat: add forward substitution`
-   `feat: record simulation steps`
-   `test: add SPD matrix validation tests`
-   `docs: explain Cholesky mathematical derivation`
-   `fix: handle non-positive pivot`
-   `refactor: separate numerical core from UI`

### Collaboration rules

-   Do not commit directly to `main` for normal feature development.
-   Do not edit the same module independently without coordination.
-   Keep Pull Requests focused on one task.
-   Do not commit `.venv`, cache folders, or generated temporary files.
-   If a function interface changes, notify the teammates using it.
-   Review changes for correctness and readability, not just whether
    they run.
-   Keep `requirements.txt` updated when dependencies change.

## 12. Definition of Done

A feature is complete only when:

-   [ ] Its implementation is committed on a feature branch.
-   [ ] It has appropriate tests.
-   [ ] Tests pass.
-   [ ] It has useful error handling.
-   [ ] It is documented.
-   [ ] A teammate has reviewed it.
-   [ ] It is merged into `main`.
-   [ ] The integrated application still runs.

The project is complete when:

-   [ ] A user can input a valid SPD matrix and vector.
-   [ ] The app explains the factorization step by step.
-   [ ] The app computes and displays the solution.
-   [ ] It displays reconstruction and residual errors.
-   [ ] Invalid inputs are handled clearly.
-   [ ] Numerical tests pass.
-   [ ] Results can be compared with NumPy.
-   [ ] Experiments and graphs are included in the report.
-   [ ] A clean installation can run the application.
-   [ ] All three team members can explain the mathematics,
    implementation, and results.

## 13. Initial Dependencies

Suggested `requirements.txt`:

``` text
numpy
matplotlib
streamlit
pytest
```

Add other dependencies only when they are actually needed. Consider
pinning tested versions before the final submission.

## 14. Running the Project

Example Windows setup:

``` powershell
git clone https://github.com/YOUR_USERNAME/cholesky-simulator.git
cd cholesky-simulator

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt

streamlit run app.py
```

If using a different operating system, adapt the virtual-environment
activation command.

## 15. Final Deliverables

At submission time, the team should provide:

1.  GitHub repository with source code and documentation.
2.  Working interactive Python application.
3.  Custom Cholesky implementation.
4.  Forward and backward substitution implementations.
5.  Step-by-step simulation.
6.  Automated tests.
7.  Numerical experiment scripts and results.
8.  Plots and comparison tables.
9.  Written project report.
10. Presentation slides.
11. Demonstration example that can be run live.

## 16. Suggested Report Outline

1.  Introduction and motivation
2.  Problem statement
3.  Mathematical foundations
4.  Cholesky algorithm and derivation
5.  Forward and backward substitution
6.  Software architecture
7.  Implementation details
8.  Simulation and visualization
9.  Validation and testing
10. Numerical experiments
11. Results and discussion
12. Limitations
13. Conclusion and future improvements
14. References
15. Appendix: pseudocode, selected code, and additional results

## 17. First Team Meeting Checklist

At the first meeting, the team should:

-   [ ] Confirm the project scope with the professor's expectations.
-   [ ] Agree that the custom algorithm will be implemented without
    relying on a ready-made factorization routine.
-   [ ] Assign the three main workstreams.
-   [ ] Agree on module interfaces and trace format.
-   [ ] Set up the GitHub repository and Python environment.
-   [ ] Select one small matrix and solve it by hand together.
-   [ ] Create the first Issues and milestones.
-   [ ] Agree on a realistic internal deadline for the MVP.

**Recommended starting point:** implement and test the Cholesky
factorization on a (3`\times3`{=tex}) matrix first. Once the numerical
core is correct, build the solver, trace, interface, and experiments
around it.
