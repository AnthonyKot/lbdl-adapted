# The Little Book of Deep Learning — adapted edition

A chapter-by-chapter adaptation of François Fleuret's
[*The Little Book of Deep Learning*](https://fleuret.org/public/lbdl.pdf) (v1.3) as a static website:
expanded explanations, links to current AI systems, interactive demos and self-check questions.

## Reading locally

Open `index.html` in a browser, or serve the folder:

```sh
python3 -m http.server 8000   # then visit http://localhost:8000
```

There's no build step and no external network dependency. KaTeX is vendored in `assets/vendor/katex`.

## Layout

```
index.html                 contents page
chapters/NN-*.html         one page per chapter
assets/style.css           shared styles (light/dark)
assets/book.js             theme toggle, reading progress, math rendering
assets/demos/*.js          interactive demos
assets/vendor/katex/       KaTeX (MIT license)
```

## License

The original book is © François Fleuret, licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
This adaptation is a derivative work under the same license: you may share and adapt it for
non-commercial purposes, with attribution, under the same terms. Additions are marked in the text
and aren't the original author's. KaTeX is distributed under the MIT license (`assets/vendor/katex/LICENSE`).
