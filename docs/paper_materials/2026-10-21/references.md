# Reference starter — verified 2026-10-21

This is a small attribution starter, not a systematic or complete related-work
review. Metadata was checked against the authors' arXiv records. The CVF HTML
page returned HTTP 403 during verification; the TCC author preprint record was
accessible. [BibTeX entries](references.bib) use verified metadata only.

| Key | Reference and primary source | Intended use |
|---|---|---|
| `dwibedi2019tcc` | Dwibedi, Aytar, Tompson, Sermanet and Zisserman. *Temporal Cycle-Consistency Learning*. CVPR 2019. [Author preprint](https://arxiv.org/abs/1904.07846) | Attribute TCC representation learning and distinguish it from the downstream NN/DTW matcher |
| `killick2012pelt` | Killick, Fearnhead and Eckley. *Optimal detection of changepoints with a linear computational cost*. JASA 107(500), 1590–1598, 2012. [Author preprint and journal metadata](https://arxiv.org/abs/1101.1438) | Attribute the PELT algorithm family; local cost, penalty and support rules are repository adaptations |
| `truong2020review` | Truong, Oudre and Vayatis. *Selective review of offline change point detection methods*. Signal Processing 167, 107299, 2020. [Author preprint and journal metadata](https://arxiv.org/abs/1801.00718) | Organize change-point methods by cost, search and complexity constraints; not a substitute for original kernel-method attribution |

The present pose encoder is not the original TCC image model, and our data do
not reproduce its benchmark. Likewise, the use of a PELT-family solver does not
establish linear end-to-end runtime for this pipeline. Literature references
describe prior methods; they do not validate our accuracy or technique claims.

Before submission, verify and add original DTW/step-pattern and open-end
alignment references, Harchaoui–Cappé kernel change-point work and the relevant
video adaptation, the exact pose extractor, recent temporal correspondence and
action-quality-assessment work, and any Tai Chi domain sources actually used.
No state-of-the-art or novelty claim should be made from this starter list.
