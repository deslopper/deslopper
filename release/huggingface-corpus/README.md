---
license: other
license_name: deslopper-noncommercial-1.0
license_link: LICENSE
language:
  - en
pretty_name: Deslopper public reference corpus
---

# Deslopper public reference corpus

The corpus contains 9,429 paragraphs from 268 pre-2023 academic papers. The recorded paper licenses are CC BY 4.0 or CC0. The distribution includes paper titles, authors, source URLs, and license URLs.

The authors offer their original corpus-level material and documentation for noncommercial use only. Each third-party paper and word list retains its own terms. Earlier CC BY 4.0 grants remain valid. [License](LICENSE) · [Data licenses](DATA_LICENSE.md)

## Purpose

The corpus supplies human academic examples for Deslopper retrieval, phrase counts, and user-facing installation tests. It helps the editor find complete human-written paragraphs that perform the same role as the section being revised.

This exact public database did not train the seven local models and was not an evaluation dataset. It is a redistributable subset of the larger pre-2023 collection used during editor development.

## Files

[Install Deslopper and download the files](https://github.com/deslopper/deslopper/blob/v0.4.0rc2/README.md#install).

* `corpus/reference.sqlite`: paragraph index and full-text search table.
* `corpus/attribution.csv`: paper-level title, author, source, and license data.
* `corpus/NOTICE.md`: extraction and attribution notes.
* `corpus/manifest.json`: file sizes and SHA256 digests.

The evidence directory contains reference counts and word lists. The third-party list licenses are in [licenses](licenses).

CC0 papers retain CC0. Other included paper text remains under CC BY 4.0.

## Authors

Siva Rajesh Kasa, Santhosh Kumar Kasa, and Owais Makroo.

## Citation

[Deslopper, arXiv:2612.41139](https://arxiv.org/abs/2612.41139)

```bibtex
@misc{kasa2026deslopper,
      title={Deslopper},
      author={Siva Rajesh Kasa and Santhosh Kumar Kasa and Owais Makroo},
      year={2026},
      eprint={2612.41139},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.41139},
}
```

[Download BibTeX](https://huggingface.co/datasets/Deslopper/deslopper-corpus/resolve/main/CITATION.bib?download=true).
