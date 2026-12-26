# Project page

Static site (no build step, no external requests) for Energy T-JEPA (Anh Trac Duc Dinh, Khang Hoang Nhat Vo).

- `index.html`, `style.css`, `main.js`: the page. `data.js`: every number shown, copied from the repository README.
- `static/`: figures (PNG metadata stripped).
- Preview: `python3 -m http.server -d project_page 8000`, then open http://localhost:8000.
- Deploy: push to `main`; `.github/workflows/pages.yml` publishes this folder to GitHub Pages
  (Settings > Pages > Source: GitHub Actions).
- Code link: https://github.com/TracDucAnh/Energy-T-JEPA. Set the Paper link in `index.html` (`data-link="paper"`) once the preprint is public.
- The anonymized copy of this page (in the anonymous repository) keeps no names; edit names only here.
