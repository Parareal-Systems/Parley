# The user guide

A small [VitePress](https://vitepress.dev) site for people who use Parley, not for those who run it. It needs Node 20 or newer.

    npm ci
    npm run dev        a preview at http://localhost:5173/ that follows your edits
    npm run build      the finished site, in .vitepress/dist

It is on GitHub Pages, at <https://parareal-systems.github.io/Parley/>. `.github/workflows/guide.yml` builds it and puts it there when a change to `guide/` reaches `main`. It is served under `/Parley/` there, so start links and images in the pages with `/` (`/voices`, `/img/chat.webp`): VitePress puts the rest in front.

- **Keep it plain:** what to press and what happens then. Setup, settings and the protocol belong in the repo's `README.md` and `docs/`.
- **Use the studio's own labels,** in bold. When a label changes there, change it here.
- **The screenshots** (`public/img/`) show sample content only: Wren, and no real addresses, names or voices.
- **The build fails on a dead link** between pages.
