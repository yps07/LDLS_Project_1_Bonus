#!/usr/bin/env python3
"""Generate the bonus report DOCX for the Mamba-3 CPU decode-step bonus."""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
PLOTS = os.path.join(ROOT, "plots")

doc = Document()

# Page setup (match main report exactly)
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = Inches(0.5)
section.bottom_margin = Inches(0.5)
section.left_margin = Inches(0.65)
section.right_margin = Inches(0.65)

# Font setup
normal_style = doc.styles["Normal"]
normal_style.font.name = "Calibri"
normal_style.font.size = Pt(10.5)
normal_style.paragraph_format.space_after = Pt(6)
normal_style.paragraph_format.line_spacing = 1.08

for hname, hsize in [("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)]:
    st = doc.styles[hname]
    st.font.name = "Calibri"
    st.font.size = Pt(hsize)
    st.font.bold = True
    st.font.color.rgb = RGBColor(0x1F, 0x3B, 0x73)
    st.paragraph_format.space_before = Pt(12)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.keep_with_next = True

MATH_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/math'

def add_math(paragraph, text):
    """Insert an OMML math run into a paragraph."""
    from lxml import etree
    oMath = etree.Element('{%s}oMath' % MATH_NS)
    r = etree.SubElement(oMath, '{%s}r' % MATH_NS)
    t = etree.SubElement(r, '{%s}t' % MATH_NS)
    t.text = text
    t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    paragraph._p.append(oMath)
    return paragraph

def add_math_para(text, italic=True, size=11, align=None, space_after=8):
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    add_math(p, text)
    if italic:
        for run in p.runs:
            run.italic = True
    for run in p.runs:
        run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space_after)
    return p

def add_bullet(text, bold_lead=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
        r.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    return p

def set_table_col_widths(table, widths):
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            cell.width = Inches(widths[idx])

def shade_cell(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)

def add_spacer():
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(2)
    return p

def add_image_with_caption(img_path, caption, width=3.5):
    """Add a centered image with a centered caption directly below it (no gap)."""
    add_spacer()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_picture(img_path, width=Inches(width))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    last.paragraph_format.space_after = Pt(0)
    # Caption immediately below image, no gap
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)
    cap.paragraph_format.space_before = Pt(2)
    cap.paragraph_format.space_after = Pt(10)
    add_spacer()

def add_table_header(table, headers, widths):
    hdr = table.add_row().cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for run in hdr[i].paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade_cell(hdr[i], "1F3B73")
    set_table_col_widths(table, widths)

def add_table_row(table, values, widths, bold_first=False):
    row = table.add_row().cells
    for i, v in enumerate(values):
        row[i].text = v
        for run in row[i].paragraphs[0].runs:
            run.font.size = Pt(10)
            if bold_first and i == 0:
                run.bold = True
    set_table_col_widths(table, widths)

# Title (blue, matching heading color)
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run("CPU Inference Project: Implementing and Benchmarking Modern LLM Architectures")
r.bold = True
r.font.size = Pt(16)
r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x73)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = subtitle.add_run("Bonus - Mamba-3 CPU Decode-Step (SISO / MIMO)")
r.italic = True
r.font.size = Pt(14)
r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x73)

authors = doc.add_paragraph()
authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = authors.add_run("Yash Priya Shastri")
r.italic = True
r.font.size = Pt(12)

doc.add_paragraph()

# 1. Hardware & Setup
doc.add_heading("1. Hardware & Setup", level=1)
p = doc.add_paragraph()
r = p.add_run("This bonus implements a CPU decode-step for Mamba-3's recurrent core, including SISO and rank-4 MIMO "
              "variants, plus a same-state-size Mamba-2 baseline. The implementation is in plain C++ (scalar + AVX2) "
              "with a CPU PyTorch reference, and includes a ")
r.bold = True
r = p.add_run("ggml custom-operator wrapper")
r.bold = True
r.italic = True

add_spacer()
table = doc.add_table(rows=0, cols=2)
table.style = "Table Grid"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
items = [
    ("CPU", "AMD Ryzen 5 5625U (6 cores / 12 threads, AVX2, no AVX-512)"),
    ("RAM", "8 GB (host), 6 GB to WSL2 (12 vCPUs)"),
    ("OS", "WSL2 Ubuntu 24.04 on Windows 11"),
    ("Compiler", "MSYS2 UCRT64 GCC 13.1 (AVX2-capable)"),
    ("Python", "3.10, PyTorch 2.7.1 CPU, NumPy 2.2.6"),
    ("State shape", "P=16 (value head dim), N=32 (state dim), 512 float64 elements (4 KiB)"),
    ("MIMO rank", "4 (input/output paths share the same recurrent state)"),
    ("Steps validated", "1,000 consecutive decode steps per case"),
    ("Peak RSS", "~16.9 MiB (C++ kernel), ~213 MiB (Python/PyTorch harness) - under 0.5 GB"),
]
for k, v in items:
    row = table.add_row().cells
    row[0].text = k
    row[1].text = v
    for run in row[0].paragraphs[0].runs:
        run.bold = True
        run.font.size = Pt(10)
    for run in row[1].paragraphs[0].runs:
        run.font.size = Pt(10)
set_table_col_widths(table, [1.3, 5.2])
add_spacer()

doc.add_paragraph()

# 2. Correctness / Validation
doc.add_heading("2. Correctness / Validation", level=1)
p = doc.add_paragraph("The CPU PyTorch reference ports the upstream pure-PyTorch equations from "
                      "selective_state_update_fused_ref_v2 (state-spaces/mamba) and the rotary preprocessing "
                      "from apply_rotary_qk_inference_reference. The upstream fused kernel is CUDA-only (asserts "
                      "CUDA tensors), so this is an independent CPU port of the reference math.")
doc.add_paragraph("Both scalar and AVX2 C++ kernels were validated against the PyTorch reference over 1,000 "
                  "consecutive steps with tolerance atol=2e-10, rtol=2e-9. Maximum absolute error was ")
r = doc.paragraphs[-1].add_run("1.33e-15")
r.bold = True
doc.paragraphs[-1].add_run(" for all Mamba-3 cases.")

add_spacer()
table = doc.add_table(rows=0, cols=4)
table.style = "Table Grid"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
add_table_header(table, ["Case", "Backend", "Max abs error", "Status"], [1.6, 1.0, 1.3, 0.9])
cases = [
    ("Mamba-3 SISO", "scalar", "1.33e-15", "PASS"),
    ("Mamba-3 SISO", "AVX2", "1.33e-15", "PASS"),
    ("Mamba-3 MIMO rank-4", "scalar", "1.33e-15", "PASS"),
    ("Mamba-3 MIMO rank-4", "AVX2", "1.33e-15", "PASS"),
    ("Mamba-2 SISO", "scalar", "1.11e-16", "PASS"),
    ("Mamba-2 SISO", "AVX2", "1.39e-16", "PASS"),
]
for c in cases:
    add_table_row(table, list(c), [1.6, 1.0, 1.3, 0.9])
add_spacer()

p = doc.add_paragraph("Error components recorded separately: SSM state, output, angle state, previous-B cache, "
                      "and previous-X cache. All components were below 1.4e-15.")

doc.add_paragraph()

# 3. Results
doc.add_heading("3. Results", level=1)

doc.add_heading("Decode step cost (1,000 steps, 7 runs, mean +/- std)", level=2)
add_spacer()
table = doc.add_table(rows=0, cols=5)
table.style = "Table Grid"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
add_table_header(table, ["Step", "Backend", "Mean (us/step)", "Std (us)", "Est. FLOP/byte"], [1.5, 1.0, 1.2, 0.9, 1.2])
results = [
    ("Mamba-2 SISO", "AVX2", "0.42", "0.07", "0.289"),
    ("Mamba-3 SISO", "scalar", "2.51", "0.43", "0.372"),
    ("Mamba-3 SISO", "AVX2", "1.77", "0.24", "0.372"),
    ("Mamba-3 MIMO rank-4", "scalar", "8.24", "0.52", "0.881"),
    ("Mamba-3 MIMO rank-4", "AVX2", "5.27", "0.29", "0.881"),
]
for r in results:
    add_table_row(table, list(r), [1.5, 1.0, 1.2, 0.9, 1.2])
add_spacer()

p = doc.add_paragraph("MIMO rank-4 took ")
r = p.add_run("3.0x")
r.bold = True
p.add_run(" the AVX2 SISO time (5.27 vs 1.77 us/step), so the extra rank work did not come at little cost. "
          "Estimated arithmetic intensity was ")
r = p.add_run("2.37x")
r.bold = True
p.add_run(" SISO (0.881 vs 0.372 FLOP/byte), while latency rose 3.0x. On this CPU the extra rank work remains "
          "visible. Unlike the GPU target described in the paper, this kernel does not hide it behind memory reads.")

doc.add_heading("Memory budget", level=2)
p = doc.add_paragraph("Peak RSS of the C++ kernel was ~16.9 MiB (rank-4 MIMO). The Python/PyTorch harness "
                      "sampled peak was ~213 MiB. Their conservative sum is under 230 MiB, comfortably below "
                      "the 0.5 GB bonus budget.")

doc.add_paragraph()

# 4. Plots
doc.add_heading("4. Plots", level=1)

add_image_with_caption(os.path.join(PLOTS, "fig1_latency.png"),
                       "Fig 1: Mamba-3 CPU decode latency (AVX2) for SISO, MIMO rank-4, and Mamba-2 SISO.",
                       width=3.5)
add_image_with_caption(os.path.join(PLOTS, "fig2_intensity.png"),
                       "Fig 2: Estimated arithmetic intensity comparison.",
                       width=3.5)
add_image_with_caption(os.path.join(PLOTS, "fig3_backend.png"),
                       "Fig 3: Scalar vs AVX2 backend latency comparison.",
                       width=3.5)

# 5. Profiling & Analysis
doc.add_heading("5. Profiling & Analysis", level=1)
p = doc.add_paragraph("Mamba-3 uses an exponential-trapezoidal update, a rotary representation for its complex state, "
                      "and an optional MIMO update. The phase advances from the data-dependent angle projection "
                      "\u03c9_t and timestep \u0394_t:")
add_math_para("\u03c6_t = \u03c6_(t-1) + \u03c0 \u0394_t tanh(\u03c9_t)")
p = doc.add_paragraph("For trapezoid coefficient \u03c4_t, the update coefficients are:")
add_math_para("\u03b1_t = exp(A \u0394_t),   \u03b2_t = (1 \u2212 \u03c4_t) \u0394_t \u03b1_t,   \u03b3_t = \u03c4_t \u0394_t")
p = doc.add_paragraph("The SISO state recurrence is:")
add_math_para("S_t = \u03b1_t S_(t-1) + \u03b2_t v_(t-1) (k_(t-1)ʳᵒᵗ)ᵀ + \u03b3_t v_t (k_tʳᵒᵗ)ᵀ")
p = doc.add_paragraph("The output readout, skip, and gate are:")
add_math_para("y_t = (S_t q_tʳᵒᵗ + D v_t) \u2299 z_t \u03c3(z_t),   \u03c3(u) = 1 / (1 + exp(\u2212u))")
p = doc.add_paragraph("Here, superscript \"rot\" denotes the rotary-transformed vector and \u2299 is element-wise "
                      "multiplication. Rank-4 MIMO sums four rank-specific writes into a shared primary SSM state "
                      "and combines rank-specific readouts. Its previous-B history is rank-specific.")

p = doc.add_paragraph("The upstream module's fused mamba3_step_fn is a CUTLASS/CuTe CUDA kernel and asserts CUDA "
                      "tensors. This project therefore ports the pure-PyTorch reference equations to CPU. The equations "
                      "and tensor contract follow upstream selective_state_update_fused_ref_v2. Rotary preprocessing "
                      "follows apply_rotary_qk_inference_reference.")

p = doc.add_paragraph("Pretrained checkpoints are public (Mamba-3 SISO 893M and MIMO 1.5B on Hugging Face) but were "
                      "not loaded for this recurrent-core test. Synthetic deterministic step tensors isolate recurrence "
                      "correctness and CPU cost without requiring model projections or multi-gigabyte weights.")

doc.add_paragraph()

# 6. ggml Wrapper
doc.add_heading("6. ggml Wrapper", level=1)
p = doc.add_paragraph("The ggml wrapper is implemented in mamba3_ggml_bench.cpp. It builds a ggml graph with a custom "
                      "Mamba-3 operator (using ggml_custom_4d) and benchmarks it like the main project's GDN driver. "
                      "The custom operator runs the full Mamba-3 decode step (RMSNorm, rotary, state update, gating, "
                      "output projection) and updates state tensors in place.")
p = doc.add_paragraph("Benchmarked at ")
r = p.add_run("2.00 us/step")
r.bold = True
p.add_run(" (1 thread) on the same AMD Ryzen 5 5625U. Build it against the "
          "llama.cpp CPU build in WSL2 using the commands in the README.")

doc.add_paragraph()

# 7. Conclusion
doc.add_heading("7. Conclusion", level=1)

# MIMO question answer (explicit)
p = doc.add_paragraph()
r = p.add_run("Answer to the MIMO question: ")
r.bold = True
p.add_run("No, rank-4 MIMO does NOT come at little cost on this CPU. The MIMO kernel took "
          "3.0x the AVX2 SISO time (5.27 vs 1.77 us/step) while estimated arithmetic intensity "
          "rose only 2.37x (0.881 vs 0.372 FLOP/byte). The extra rank work (4x input/output paths "
          "summed into the same recurrent state) remains clearly visible in latency. Unlike the GPU "
          "target described in the Mamba-3 paper, where memory traffic can hide extra rank compute, "
          "this CPU kernel is compute-bound enough that the rank-4 overhead is not absorbed. "
          "MIMO is beneficial for model quality (rank-4 mixing) but carries a measurable CPU cost.")

bullets = [
    ("The recurrent state is fixed at ", "P*N=512 float64 elements (4 KiB)", ", giving a compact recurrent state."),
    ("MIMO rank-4 took ", "3.0x", " the AVX2 SISO time (5.27 vs 1.77 us/step), so the extra work did not come at little cost."),
    ("Estimated arithmetic intensity rose ", "2.37x", " (0.881 vs 0.372 FLOP/byte) while latency rose 3.0x."),
    ("On this CPU the extra rank work remains visible. Unlike the GPU target described in the paper, this kernel does not hide it behind memory reads.", None, None),
    ("All kernels match the PyTorch reference within ", "1.33e-15", " over 1,000 steps."),
    ("Memory budget: kernel peak ", "~16.9 MiB", ", harness ", "~213 MiB", " - under 0.5 GB."),
    ("ggml wrapper implemented and benchmarked at ", "2.00 us/step", " (1 thread)."),
]
for b in bullets:
    p = doc.add_paragraph(style="List Bullet")
    for part in b:
        if part is None:
            continue
        if part.startswith("~") or part.startswith("3.0x") or part.startswith("2.37x") or part.startswith("1.33e") or part.startswith("2.00") or part.startswith("P*N") or part.startswith("~16") or part.startswith("~213"):
            r = p.add_run(part)
            r.bold = True
        else:
            r = p.add_run(part)
            r.font.size = Pt(10.5)

doc.save(os.path.join(ROOT, "report.docx"))
print("Wrote bonus/mamba3_cpu/report.docx")
