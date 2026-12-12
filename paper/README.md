# Donor-guided margin editing

[Read the paper](DGME-paper.pdf) · [LaTeX source](DGME-paper.tex) · [Table and figure evidence](../benchmarks/paper_evidence/README.md)

From the repository root, build the manuscript with Tectonic.

```sh
tectonic paper/DGME-paper.tex
python benchmarks/paper_evidence/verify.py --tex paper/DGME-paper.tex
```

All figures and references are in the TeX file. Tectonic may need network access on its first run to fetch the TeX packages. The second command uses the Python standard library and local evidence files. Rebuilding the PDF with a different TeX distribution may change the line breaks and metadata.

## Figure 1 in the repository overview

[Figure 1](figure-1.png) is a direct rendering of the diagram and caption on the first page. To refresh it with Poppler from the repository root, use the following command for this edition.

```sh
pdftoppm -f 1 -l 1 -r 288 -x 264 -y 1746 -W 1920 -H 724 -png -singlefile paper/DGME-paper.pdf paper/figure-1
```

Check the crop whenever the first page changes. The evidence checker verifies which questions and tokens are underlined in the TeX source.
