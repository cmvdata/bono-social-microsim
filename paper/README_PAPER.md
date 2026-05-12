# Compilación del paper

Fuente LaTeX: `paper.tex`. Bibliografía: `references.bib`. La figura del cuadrante EI-EE se referencia como `../output/figuras/fig2_ei_ee_quadrant.png` y se genera al ejecutar el módulo de targeting (ver README en la raíz).

## Local

Requisitos: distribución LaTeX completa (TeX Live, MiKTeX). Paquetes usados: `elsarticle`, `amsmath`, `amssymb`, `booktabs`, `multirow`, `eurosym`, `graphicx`, `tabularx`, `caption`, `siunitx`, `hyperref`, `natbib`.

```bash
cd paper
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

Salida: `paper.pdf`.

## Overleaf

1. Crear proyecto nuevo, subir `paper.tex` y `references.bib`.
2. Subir `output/figuras/fig2_ei_ee_quadrant.png` a una carpeta `figuras/` dentro del proyecto.
3. En `paper.tex`, cambiar la ruta de `\includegraphics` de `../output/figuras/fig2_ei_ee_quadrant.png` a `figuras/fig2_ei_ee_quadrant.png`.
4. Compilador: pdfLaTeX. Bibliografía: BibTeX (no biber).
