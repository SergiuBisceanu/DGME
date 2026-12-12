# Donor-guided margin editing

[Read the paper](DGME-paper.pdf) · [LaTeX source](DGME-paper.tex) · [Table and figure evidence](../benchmarks/paper_evidence/README.md)

From the repository root, build the manuscript with Tectonic.

```sh
tectonic paper/DGME-paper.tex
python benchmarks/paper_evidence/verify.py --tex paper/DGME-paper.tex
```

All figures and references are in the TeX file. Tectonic may need network access on its first run to fetch the TeX packages. The second command uses the Python standard library and local evidence files. Rebuilding the PDF with a different TeX distribution may change the line breaks and metadata.
