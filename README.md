# Research

Central repository for research projects by [Yihao Hu](https://github.com/huiihao).
Each project lives in its own top-level folder with a consistent layout:

```
<project>/
├── README.md      project overview, status, and reproduction notes
├── paper/         manuscripts, figures, and submission packages
├── code/          source code and small data needed to run it
├── data/          data policy, manifests of large files, pointers
└── notes/         research notes, logs, status records
```

## Projects

- [`ame84/`](ame84/) — AME(8,4): existence of an absolutely maximally entangled
  state of eight ququarts, equivalently a pure `[[8,0,5]]_4` quantum MDS code or
  a `((7,4,4))_4` code. Status: open; this project reports a numerical
  near-solution, structured no-go results, and an undecided moment-relaxation
  level.

## Data policy

- Files smaller than 5 MB may be committed under `code/` or `paper/ancillary/`.
- Larger data files are not committed. Each project has `data/MANIFEST.md` and
  `data/large_files.csv` listing them, with sizes and regeneration instructions.
- Do not commit credentials, tokens, private keys, or third-party copyrighted
  PDFs.

## Adding a new project

Copy `TEMPLATE/` to `<project-name>/`, fill in the README, and keep the same
folder layout. Commit only source, small data, and notes; list large data in
`data/MANIFEST.md`.

## License

Code is released under the MIT License (see `LICENSE`). Manuscripts retain the
author's copyright and are not covered by the MIT License unless a project
states otherwise.
