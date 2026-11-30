# Technical report (LaTeX)

`main.tex` is the technical report, `refs.bib` its bibliography and
`figures/` its images. `main.pdf` is a compiled copy of the current draft.

## Build

```bash
latexmk -pdf main.tex
# or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

On Overleaf, upload the whole `report/` folder and compile `main.tex` with pdfLaTeX.

## Before submitting

The results come from the final training run (2026-11-30, 517 samples).
A few cells still wait for values from `artifacts/report.md`.

* Numbers to refresh are highlighted in yellow: `\prelim{...}` in the source.
* Red boxes, `\UPDATE{...}`, say what to change after the final retrain and
  where to find the value (`artifacts/report.md`, `report.json` or MLflow).
* Blue boxes, `\TOFILL{...}`, are for the author: full name, student ID,
  university and course.

When everything is final, set `\showupdatesfalse` near the top of `main.tex`.
The highlights and boxes then disappear from the PDF.
