# Technical report (LaTeX)

`main.tex` is the technical report, `refs.bib` its bibliography and
`figures/` its images. `main.pdf` is a compiled copy of the current draft.

## Build

```bash
latexmk -pdf main.tex
# or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

On Overleaf, upload the whole `report/` folder and compile `main.tex` with pdfLaTeX.

## Status

The report holds the final results (training run of 2026-11-30, 517
samples) and is built with `\showupdatesfalse`, so no highlights or note
boxes appear. Before submitting, fill in the title page in `main.tex`: your
full name, student ID, university and course. These are the `\TOFILL{...}`
lines. To see the boxes again while editing, set `\showupdatestrue`.
