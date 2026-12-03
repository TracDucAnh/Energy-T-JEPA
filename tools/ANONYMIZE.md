# Releasing the code anonymously (Anonymous GitHub)

This guide stays in `tools/`, outside the release: it and `tools/anonymize.sh` name the authors.

## What is in the release (`../anonymize/`, next to this repository)

| Path | Source | Changes |
|---|---|---|
| `src/`, `configs/`, `scripts/`, `requirements.txt` | this repository | none (verbatim copies) |
| `modal_runs/app.py` | `modal_runs/app.py` | Modal profile name → `<your-profile>` |
| `assets/*.png` | `results/paper_figures/…`, `docs/ETJEPA.png` | every PNG text/EXIF/time chunk removed (the architecture PNG embedded its draw.io source) |
| `README.md`, `docs/*.md` | written in English by hand | results, tables and figures; no machine names, accounts, prior-work references, git hashes or author-only to-do items |
| `.gitignore` | new | data, runs, results, fonts, checkpoints |

Not released: `paper/`, the proposal (`docs/Energy-T-JEPA.tex`), the original Vietnamese docs, `data/`,
`runs/`, `results/`, `fonts/` (Times New Roman is proprietary), logs (`train.log` and `run_info.txt` record
the hostname and the git commit) and the git history of this repository.

## 1. Refresh and scan

```bash
bash tools/anonymize.sh          # copy code + figures, strip image metadata, scan
bash tools/anonymize.sh --check  # scan only
```

The scan fails (exit code 1) on: author names, usernames, email addresses, the GPU host name, local paths
(`/Users/`, `/home/`), a Modal profile, references to our own prior or concurrent submissions, git hashes,
Vietnamese text, files that must not ship (`.pt`, `.tex`, `.ttf`, `.jsonl`, `run_info.txt`, `.env`,
`__pycache__`, `.DS_Store`), metadata left in PNG/PDF files, and an identifying commit author in
`../anonymize/.git`. Re-run it after every change to the code or the docs.

When the code changes, only `tools/anonymize.sh` is needed. When results change, update the tables and
captions in `../anonymize/README.md` by hand (the figures are copied by the script).

## 2. Create the repository to anonymize

The release folder lives outside this repository (`../anonymize/`; another location with `OUT=<path>`) and
becomes its own repository, with a single neutral commit. From this repository's root:

```bash
cd ../anonymize
git init -b main
git config user.name  "Anonymous"
git config user.email "anonymous@example.com"
git add -A
git commit -m "Code for the Energy T-JEPA submission"
cd -
bash tools/anonymize.sh --check   # also checks the commit author
```

Push it to a new GitHub repository (private is fine: Anonymous GitHub reads it through your GitHub login).
Give it a neutral name such as `energy-tjepa`; the repository name is hidden by Anonymous GitHub anyway.

```bash
cd ../anonymize
git remote add origin git@github.com:<account>/energy-tjepa.git
git push -u origin main
```

Later updates: `bash tools/anonymize.sh`, then `git add -A && git commit -m "Update" && git push` inside
`../anonymize/`. Anonymous GitHub picks up the new commit (update it from its dashboard if it does not refresh).

## 3. Anonymous GitHub

1. Go to https://anonymous.4open.science and log in with GitHub.
2. "Anonymize a repository": paste the repository URL, branch `main`.
3. **Terms to anonymize**, one per line (each is replaced by `XXXX` in every file and path): your full name,
   GitHub username, email, Modal profile, host names, and the GitHub account of every co-author. The scan has
   already removed them; the terms are a second line of defense.
4. Options: enable **"Update"** (follows new commits), **disable** "Link" (keeps links to the original
   repository hidden), keep images enabled (the README figures are relative paths and render). Set
   an **expiration date** after the end of the review period.
5. Choose an id (e.g. `energy-tjepa`). The link `https://anonymous.4open.science/r/energy-tjepa` goes in the
   paper, as a footnote of the abstract or of the reproducibility section.
6. Open the link in a private browser window and check: README, tables, every figure, and that no file shows
   a name or path.

## 4. In the paper

- **Cite the link, not a GitHub URL.** No `github.com/<account>` in the PDF.
- **Our own work.** ICML is double-blind: cite earlier work of ours in the third person ("Prior work showed
  …"), never "our previous work". A paper of ours that is itself under review must be cited anonymously and
  submitted as anonymized supplementary material; do not describe it as ours.
- **PDF metadata.** Overleaf's PDF can carry the project title; set
  `\hypersetup{pdfauthor={}, pdftitle={...}}` and check with `pdfinfo main.pdf`. Figures produced by
  matplotlib carry no author; diagrams exported from draw.io may, so export the architecture figure as a PDF
  and check it with `pdfinfo` too.
- **Acknowledgements and funding** are removed for the submission.
- **Compute accounts** (cluster or cloud names tied to an institution) do not appear; "one A100-80GB GPU" is
  enough.

## 5. Alternative: a zip in the supplementary material

```bash
bash tools/anonymize.sh --zip    # → ../energy_tjepa_code.zip (no .git, no .DS_Store, no file attributes)
```

The zip holds the same files as the anonymous repository and can be uploaded as supplementary material
instead of, or in addition to, the link.

## Checklist before submission

- [ ] `bash tools/anonymize.sh --check` prints `scan: clean`.
- [ ] The commit author in `../anonymize/` is neutral.
- [ ] The Anonymous GitHub page, opened in a private window, shows no name, account, path or host.
- [ ] Figures render on the page; tables match the paper.
- [ ] The paper links to `anonymous.4open.science`, not to GitHub.
- [ ] `pdfinfo` on the submitted PDF shows no author.
- [ ] No "our previous work" in the text; anonymized copies of concurrent submissions are attached.
