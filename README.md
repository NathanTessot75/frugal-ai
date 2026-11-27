# Frugal by Design

**From naive loops to a 91 % CNN under an inference-energy budget**

Technical report and code from my practical work at the PSL Week *Frugal AI: Rethinking model design and objective for a sustainable future* (PSL University, hosted at ESPCI, November 2026).

📄 **[Read the report (PDF)](report/frugal_by_design.pdf)**

Energy is time multiplied by power, so on a given machine a faster program is a more frugal one. The report follows this idea through two exercises:

1. **The kernel.** Dense matrix multiplication, the operation underneath most of deep learning, taken from triple loops in Python to multi-threaded OpenBLAS, with every step measured on one machine.
2. **The model.** A small convolutional network for cats versus dogs (ASIRRA), designed under a fixed budget on inference time.

## Key results

| Result | What it measures |
|---|---|
| **×135&nbsp;000** | matrix-product throughput, from naive Python to 8-thread OpenBLAS, on the same workstation |
| **5.9×&nbsp;then&nbsp;3×** | OpenBLAS speed-up on the 8 performance cores, then once the efficiency cores join |
| **91.5&nbsp;% in&nbsp;1.35&nbsp;s** | test accuracy on 2048 images, on CPU, using 27 % of a 5 s budget |

<p align="center"><img src="report/figures/fig1.png" width="560" alt="Matrix-product throughput, from naive Python to 8-thread OpenBLAS"></p>

## Contents

```
part1-matmul/
  01_python_numpy_numba.ipynb   naive loops, NumPy, Numba
  02_c_versions_v1_v3.ipynb     C versions v1 to v3, optimisation levels, compiler flags
  03_c_simd_openmp.ipynb        manual SIMD (v4) and OpenMP
  matmul.c                      v1 (naive), v2 (local sum), v3 (transposed operand)
  matmul_vect.c                 v4 (GCC vectors of 8 floats), OpenMP over the columns of C
  matmul_vect_i.c               v4, OpenMP over the rows of C
part2-cnn/
  cnn_cpu_workstation_R5.ipynb  final model on CPU: 91.5 %, 1352 ms (outputs included)
  cnn_gpu_colab_R3.ipynb        GPU version on a Colab T4: 88.6 %, 259 ms
report/
  frugal_by_design.pdf          the report
  frugal_by_design.tex          LaTeX source (XeLaTeX, Libertinus fonts)
  figures/                      the five figures
```

## Running the code

**Part I.** Python 3 with NumPy, Numba and Matplotlib; gcc; OpenBLAS (`libopenblas-dev` on Debian or Ubuntu). Run the three notebooks in order from `part1-matmul/`: each one saves its results to JSON for the next. The OpenMP runs are described at the end of the third notebook.

**Part II.** The notebooks build [CIANNA](https://github.com/Deyht/CIANNA) and download the ASIRRA images themselves (the data is not in this repository). They also need Albumentations and OpenCV. The CPU version uses CIANNA's OpenBLAS backend; the GPU version needs CUDA (it was run on Google Colab).

The measurements in the report come from three platforms: a workstation with an Intel Core i7-12700, a Colab VM and a Colab T4 GPU. Absolute numbers depend on the machine; Table 2 of the report says which figure comes from which platform.

## Credits

- The PSL Week *Frugal AI* was taught by David Cornu and Aristide Doussot. Their course materials are at [Deyht/frugal_ai](https://github.com/Deyht/frugal_ai). The base of the C programs (timing, matrix creation, check against OpenBLAS) and of the Part II notebooks (data helpers, training loop) comes from these materials; the course instructions were removed from the notebooks.
- [CIANNA](https://github.com/Deyht/CIANNA), by David Cornu, is the neural-network framework used in Part II.
- ASIRRA dataset: J. Elson, J. R. Douceur, J. Howell, J. Saul, *Asirra: a CAPTCHA that exploits interest-aligned manual image categorization*, ACM CCS 2007.

## Licence

My own code and the report are under the [MIT licence](LICENSE). The parts that come from the course materials belong to their authors.

---

Nathan Tessot · CPES Data Science, PSL University · [LinkedIn](https://www.linkedin.com/in/nathan-tessot-081429379)
