# Third-party notices

ArGEnT is distributed under the GNU General Public License version 3
(GPL-3.0-only); see [LICENSE](LICENSE). This repository also includes code
from the projects listed below. Their original license terms and copyright
notices are retained in the accompanying license files.

## Transolver

- Local file: `ArGEnT/nn_module/Transolver.py`, adapted for ArGEnT.
- Source: https://github.com/thuml/Transolver
- Copyright (c) 2024 THUML @ Tsinghua University.
- Upstream license: MIT; see [license text](licenses/Transolver.MIT.txt).

## Transolver++

- Local file: `ArGEnT/nn_module/TransolverPlus.py`, adapted for ArGEnT.
- Source: https://github.com/thuml/Transolver_plus
- Copyright (c) 2025 THUML @ Tsinghua University.
- Upstream license: MIT; see [license text](licenses/TransolverPlus.MIT.txt).

## SOAP

- Local file: `ArGEnT/SOAP/soap.py`.
- Source: https://github.com/nikhilvyas/SOAP
- Copyright (c) 2024 Nikhil Vyas.
- Upstream license: MIT; see [license text](licenses/SOAP.MIT.txt).

The SOAP implementation also identifies code derived from:

- GaLore: https://github.com/jiaweizzhao/GaLore/blob/master/galore_torch/galore_projector.py
  — Apache License 2.0; see [license text](licenses/GaLore.Apache-2.0.txt).
- PyTorch's AdamW optimizer: https://github.com/pytorch/pytorch
  — BSD 3-Clause; see [license text and copyright notices](licenses/PyTorch.BSD-3-Clause.txt).

The original derivation comments are retained in `ArGEnT/SOAP/soap.py`.

## DeepXDE geometry and sampling code

- Local directory: `ArGEnT/geometry/`.
- Source: https://github.com/lululxvi/deepxde/tree/master/deepxde/geometry
- Attribution: Lu Lu and the DeepXDE contributors.
- Upstream license: GNU Lesser General Public License version 2.1;
  see [license text](licenses/DeepXDE.LGPL-2.1.txt).

These files include adaptations for ArGEnT's NumPy-based geometry and
sampling interfaces. File-level attribution notices were added on 2026-10-02.
The upstream LGPL terms are preserved; the combined ArGEnT project is
distributed under GPL-3.0-only.

External packages installed through `requirements.txt` retain their own licenses.
