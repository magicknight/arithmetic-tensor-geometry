# Arithmetic Tensor Geometry · 算术张量几何

[English companion](https://scanline.cn/arithmetic-tensor-geometry/) · [中文互动站](https://scanline.cn/arithmetic-tensor-geometry/zh.html)

[Amazon Paperback](https://www.amazon.com/dp/B0HYF2PCZN) · [Amazon Kindle](https://www.amazon.com/dp/B0HYDZVQ4T) · [English PDF (Leanpub)](https://leanpub.com/arithmetic-tensor-geometry) · [Chinese PDF (Leanpub)](https://leanpub.com/arithmetic-tensor-geometry-zh)

Zhihua Liang · 梁植华

Open index.html for English or zh.html for Chinese in the website package. Both work offline. The smaller labs archive contains the computational materials only.

In the extracted directory, use Python 3.10 or later.

    python3 -m pip install numpy sympy
    python3 en/labs/run_all_labs.py
    python3 labs/run_all_labs.py
    python3 verification/verify_atg.py

The first two runners execute the English and Chinese versions of one warm-up and ten chapter experiments. The verification script rewrites verification/verification_report.json with twelve finite or symbolic checks.

Use the Lean source inside a compatible Mathlib project. The axiom report covers eighteen foundational lemmas. These checks do not establish all claims made in the book.

解压后可离线打开 zh.html。单独的实验包只含计算与验证材料。两个实验入口分别运行同一套实验的英文版和中文版。运行验证脚本会更新本地 JSON 报告。Lean 文件需要 Mathlib，证明范围限于其中列明的十八条基础引理。

Copyright © 2026 Zhihua Liang. All rights reserved.
