# Project page

Static site (no build step, no external requests) for the Energy T-JEPA anonymous submission.

- `index.html`, `style.css`, `main.js`: the page. `data.js`: every number shown, copied from the repository README.
- `static/`: figures (PNG metadata stripped).
- Preview: `python3 -m http.server -d project_page 8000`, then open http://localhost:8000.
- Deploy: push to `main`; `.github/workflows/pages.yml` publishes this folder to GitHub Pages
  (Settings > Pages > Source: GitHub Actions).
- Set the Code and Paper links in `index.html` (`data-link` attributes) once the anonymous URLs exist.
