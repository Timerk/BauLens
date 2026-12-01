# Data licences and attribution

The [MIT licence](LICENSE) applies to BauLens code. The dataset records below were verified on
2026-11-26 (Wikipedia corpus: 2026-11-30).

## Concrete Compressive Strength

- Source and dataset identifier are the [UCI Machine Learning Repository, ID 165](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
  and [DOI 10.24432/C5PK67](https://doi.org/10.24432/C5PK67).
- Licence is [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
  as stated on the UCI record.
- BauLens downloads the 1,030-row workbook for compressive-strength regression. The
  redistributed `tests/fixtures/concrete_sample.csv` is a 60-row subset sampled with
  `random_state=42` and exported in source row order. Column names were converted to
  snake_case. Measurements retain the original units and values.

Yeh, I.-C. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository.
[10.24432/C5PK67](https://doi.org/10.24432/C5PK67).

```bibtex
@misc{yeh1998concrete,
  author = {Yeh, I-Cheng},
  title = {Concrete Compressive Strength},
  year = {1998},
  publisher = {UCI Machine Learning Repository},
  doi = {10.24432/C5PK67},
  url = {https://doi.org/10.24432/C5PK67}
}
```

## Concrete Crack Images for Classification

- Source and dataset identifier are [Mendeley Data, version 2](https://data.mendeley.com/datasets/5y9wdsg2zt/2)
  and [DOI 10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2).
- Licence is [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
  as stated on the Mendeley Data record.
- BauLens downloads 40,000 images for crack classification and keeps the archive and real
  images local. Test images are generated from noise and drawn lines.

Özgenel, Ç. F. (2019). *Concrete Crack Images for Classification* [Dataset, version 2].
Mendeley Data. [10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2).

The dataset record also requests citation of the following paper.

Özgenel, Ç. F., & Gönenç Sorguç, A. (2018). Performance comparison of pretrained convolutional
neural networks on crack detection in buildings. *Proceedings of the 35th International
Symposium on Automation and Robotics in Construction*, 693–700.
[10.22260/ISARC2018/0094](https://doi.org/10.22260/ISARC2018/0094).

The publisher record additionally lists this paper among the references to cite.

Zhang, L., Yang, F., Zhang, Y. D., & Zhu, Y. J. (2016). Road crack detection using deep
convolutional neural network. *2016 IEEE International Conference on Image Processing (ICIP)*,
3708–3712. [10.1109/ICIP.2016.7533052](https://doi.org/10.1109/ICIP.2016.7533052).

```bibtex
@misc{ozgenel2019cracks,
  author = {Özgenel, Çağlar Fırat},
  title = {Concrete Crack Images for Classification},
  year = {2019},
  publisher = {Mendeley Data},
  version = {2},
  doi = {10.17632/5y9wdsg2zt.2},
  url = {https://doi.org/10.17632/5y9wdsg2zt.2}
}

@inproceedings{ozgenel2018performance,
  author = {Özgenel, Çağlar Fırat and Gönenç Sorguç, Arzu},
  title = {Performance Comparison of Pretrained Convolutional Neural Networks on Crack Detection in Buildings},
  booktitle = {Proceedings of the 35th International Symposium on Automation and Robotics in Construction},
  year = {2018},
  pages = {693--700},
  doi = {10.22260/ISARC2018/0094},
  url = {https://doi.org/10.22260/ISARC2018/0094}
}
```

## LUMO – Leibniz University Test Structure for Monitoring

- Source and dataset identifier are the [LUH Research Data Repository record](https://data.uni-hannover.de/dataset/lumo)
  and [DOI 10.25835/0027803](https://doi.org/10.25835/0027803).
- Licence is [Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/)
  as stated on the repository record (verified on 2026-11-30).
- BauLens downloads the 12 monthly structural metafiles `SHMTS_<yyyymm>_meta_struct.mat`
  (August 2020 to July 2021, about 60 MB) for damage detection, without an account, and
  keeps them local. It does not use the raw 10-minute signals or the password-protected
  meteorological data. Tests use synthetic files from `baulens.data.synthetic_lumo`, which
  contain no LUMO measurements.

Wernitz, S., Hofmeister, B., Jonscher, C., Grießmann, T., & Rolfes, R. (2021). *LUMO –
Leibniz University Test Structure for Monitoring* [Dataset]. LUIS, Leibniz University
Hannover. [10.25835/0027803](https://doi.org/10.25835/0027803).

The dataset documentation refers to the following paper for a general description.

Wernitz, S., Hofmeister, B., Jonscher, C., Grießmann, T., & Rolfes, R. (2022). A new
open-database benchmark structure for vibration-based Structural Health Monitoring.
*Structural Control and Health Monitoring*, 29(11), e3077.
[10.1002/stc.3077](https://doi.org/10.1002/stc.3077).

```bibtex
@misc{wernitz2021lumo,
  author = {Wernitz, Stefan and Hofmeister, Benedikt and Jonscher, Clemens and Grießmann, Tanja and Rolfes, Raimund},
  title = {{LUMO} -- Leibniz University Test Structure for Monitoring},
  year = {2021},
  publisher = {LUIS, Leibniz University Hannover},
  doi = {10.25835/0027803},
  url = {https://doi.org/10.25835/0027803}
}

@article{wernitz2022benchmark,
  author = {Wernitz, Stefan and Hofmeister, Benedikt and Jonscher, Clemens and Grießmann, Tanja and Rolfes, Raimund},
  title = {A New Open-Database Benchmark Structure for Vibration-Based Structural Health Monitoring},
  journal = {Structural Control and Health Monitoring},
  year = {2022},
  volume = {29},
  number = {11},
  pages = {e3077},
  doi = {10.1002/stc.3077}
}
```
## German Wikipedia articles on building materials (retrieval corpus)

- Source is the German Wikipedia. BauLens downloads the raw wikitext of 37 articles at the
  pinned revisions below (`https://de.wikipedia.org/w/index.php?oldid=<revision>&action=raw`)
  and verifies each file against the SHA-256 in [`configs/datasets.yaml`](configs/datasets.yaml).
  The articles are not committed; `baulens data download documents` fetches them into
  `data/raw/documents/`.
- Licence is [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/)
  for edits since 7 June 2023 and [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
  for earlier edits, as stated in the [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)
  and the [licence update notice](https://creativecommons.org/2023/06/29/wikipedia-moves-to-cc-4-0-licenses/).
  A pinned revision can contain text from both periods. Verified on 2026-11-30.
- Authors are the contributors listed in each article's version history (follow the revision
  link and open "Versionsgeschichte").
- Changes: BauLens strips markup, references, templates, files, categories and the literature
  and link sections, flattens tables to one row per line and splits the text into chunks
  ([`src/baulens/retrieval/corpus.py`](src/baulens/retrieval/corpus.py)).
- Verbatim excerpts: the short gold quotes in [`data/retrieval/questions.yaml`](data/retrieval/questions.yaml)
  are unmodified sentences or sentence parts of the pinned revisions. BauLens does not establish
  per sentence when each was written. Each excerpt is therefore reproduced under the licence of
  the text it comes from: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) for
  text from edits before 7 June 2023, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
  for later text, in both cases with the attribution in this section (article, revision link,
  authors via the version history) and without changes. The "later version" clause of
  CC BY-SA 3.0 applies to adaptations, so it is not used for these verbatim copies.
- Adapted material, distributed under CC BY-SA 4.0 with the attribution in this section (for
  text available only under CC BY-SA 3.0 this relies on its licence-compatibility clause for
  adaptations): the recorded model answers in `data/retrieval_replays/answers/`, the review
  notes in `data/retrieval/review.yaml` and the example answers quoted in
  [`docs/results/retrieval.md`](docs/results/retrieval.md).
- The questions, reference answers and the code that produced the answers are BauLens's own
  (MIT). `data/retrieval_replays/dense_rankings.jsonl` holds only chunk IDs and scores.
- The test fixtures in `tests/fixtures/retrieval/` are short texts written for BauLens (MIT);
  they are not Wikipedia text.

| Article | Revision | ID in BauLens |
| --- | ---: | --- |
| [Alkali-Kieselsäure-Reaktion](https://de.wikipedia.org/w/index.php?title=Alkali-Kiesels%C3%A4ure-Reaktion&oldid=270120434) | 270120434 | `alkali-kieselsaeure-reaktion` |
| [Beton](https://de.wikipedia.org/w/index.php?title=Beton&oldid=272401683) | 272401683 | `beton` |
| [Betondeckung](https://de.wikipedia.org/w/index.php?title=Betondeckung&oldid=240771212) | 240771212 | `betondeckung` |
| [Betonfertigteil](https://de.wikipedia.org/w/index.php?title=Betonfertigteil&oldid=270077302) | 270077302 | `betonfertigteil` |
| [Betoninstandsetzung](https://de.wikipedia.org/w/index.php?title=Betoninstandsetzung&oldid=267024190) | 267024190 | `betoninstandsetzung` |
| [Betonzusatzmittel](https://de.wikipedia.org/w/index.php?title=Betonzusatzmittel&oldid=256312039) | 256312039 | `betonzusatzmittel` |
| [Bewehrung](https://de.wikipedia.org/w/index.php?title=Bewehrung&oldid=267756148) | 267756148 | `bewehrung` |
| [Bewehrungsstahl](https://de.wikipedia.org/w/index.php?title=Bewehrungsstahl&oldid=271149725) | 271149725 | `bewehrungsstahl` |
| [Carbonbeton](https://de.wikipedia.org/w/index.php?title=Carbonbeton&oldid=271350757) | 271350757 | `carbonbeton` |
| [Druckfestigkeit](https://de.wikipedia.org/w/index.php?title=Druckfestigkeit&oldid=261284638) | 261284638 | `druckfestigkeit` |
| [Expositionsklasse](https://de.wikipedia.org/w/index.php?title=Expositionsklasse&oldid=265351477) | 265351477 | `expositionsklasse` |
| [Faserbeton](https://de.wikipedia.org/w/index.php?title=Faserbeton&oldid=271779794) | 271779794 | `faserbeton` |
| [Flugasche](https://de.wikipedia.org/w/index.php?title=Flugasche&oldid=266230019) | 266230019 | `flugasche` |
| [Gesteinskörnung](https://de.wikipedia.org/w/index.php?title=Gesteinsk%C3%B6rnung&oldid=268272361) | 268272361 | `gesteinskoernung` |
| [Hüttensand](https://de.wikipedia.org/w/index.php?title=H%C3%BCttensand&oldid=265956498) | 265956498 | `huettensand` |
| [Kalksandstein](https://de.wikipedia.org/w/index.php?title=Kalksandstein&oldid=271810584) | 271810584 | `kalksandstein` |
| [Leichtbeton](https://de.wikipedia.org/w/index.php?title=Leichtbeton&oldid=268341076) | 268341076 | `leichtbeton` |
| [Mauerwerk](https://de.wikipedia.org/w/index.php?title=Mauerwerk&oldid=272202706) | 272202706 | `mauerwerk` |
| [Mörtel](https://de.wikipedia.org/w/index.php?title=M%C3%B6rtel&oldid=271720615) | 271720615 | `moertel` |
| [Opus caementicium](https://de.wikipedia.org/w/index.php?title=Opus_caementicium&oldid=266829695) | 266829695 | `opus-caementicium` |
| [Porenbeton](https://de.wikipedia.org/w/index.php?title=Porenbeton&oldid=272391026) | 272391026 | `porenbeton` |
| [Recyclingbeton](https://de.wikipedia.org/w/index.php?title=Recyclingbeton&oldid=265955700) | 265955700 | `recyclingbeton` |
| [Rückprallhammer](https://de.wikipedia.org/w/index.php?title=R%C3%BCckprallhammer&oldid=269701774) | 269701774 | `rueckprallhammer` |
| [Schalung (Beton)](https://de.wikipedia.org/w/index.php?title=Schalung_(Beton)&oldid=267091087) | 267091087 | `schalung-beton` |
| [Schäden an Betonbauwerken](https://de.wikipedia.org/w/index.php?title=Sch%C3%A4den_an_Betonbauwerken&oldid=257918870) | 257918870 | `schaeden-an-betonbauwerken` |
| [Selbstverdichtender Beton](https://de.wikipedia.org/w/index.php?title=Selbstverdichtender_Beton&oldid=263685851) | 263685851 | `selbstverdichtender-beton` |
| [Sichtbeton](https://de.wikipedia.org/w/index.php?title=Sichtbeton&oldid=271126653) | 271126653 | `sichtbeton` |
| [Silikastaub](https://de.wikipedia.org/w/index.php?title=Silikastaub&oldid=272037792) | 272037792 | `silikastaub` |
| [Spannbeton](https://de.wikipedia.org/w/index.php?title=Spannbeton&oldid=263685856) | 263685856 | `spannbeton` |
| [Spritzbeton](https://de.wikipedia.org/w/index.php?title=Spritzbeton&oldid=268373709) | 268373709 | `spritzbeton` |
| [Stahlbeton](https://de.wikipedia.org/w/index.php?title=Stahlbeton&oldid=270800923) | 270800923 | `stahlbeton` |
| [Stahlfaserbeton](https://de.wikipedia.org/w/index.php?title=Stahlfaserbeton&oldid=270174370) | 270174370 | `stahlfaserbeton` |
| [Textilbeton](https://de.wikipedia.org/w/index.php?title=Textilbeton&oldid=267562418) | 267562418 | `textilbeton` |
| [Ultrahochfester Beton](https://de.wikipedia.org/w/index.php?title=Ultrahochfester_Beton&oldid=272407539) | 272407539 | `ultrahochfester-beton` |
| [Wasserzementwert](https://de.wikipedia.org/w/index.php?title=Wasserzementwert&oldid=249643167) | 249643167 | `wasserzementwert` |
| [Zement](https://de.wikipedia.org/w/index.php?title=Zement&oldid=270003193) | 270003193 | `zement` |
| [Zementklinker](https://de.wikipedia.org/w/index.php?title=Zementklinker&oldid=265022944) | 265022944 | `zementklinker` |
Wikipedia contributors. Articles listed above, *Wikipedia, Die freie Enzyklopädie*, revisions
as listed, retrieved 2026-11-30. Licensed under CC BY-SA 4.0.

## SDNET2018

Optional dataset for future external evaluation. BauLens currently uses the Mendeley images
for crack classification. The [Utah State University dataset record](https://digitalcommons.usu.edu/all_datasets/48/)
lists [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Maguire, M., Dorafshan, S., & Thomas, R. J. (2018). *SDNET2018: A concrete crack image dataset
for machine learning applications* [Dataset]. Utah State University.
[10.15142/T3TD19](https://doi.org/10.15142/T3TD19).

```bibtex
@misc{maguire2018sdnet,
  author = {Maguire, Marc and Dorafshan, Sattar and Thomas, Robert J.},
  title = {{SDNET2018}: A Concrete Crack Image Dataset for Machine Learning Applications},
  year = {2018},
  publisher = {Utah State University},
  doi = {10.15142/T3TD19},
  url = {https://doi.org/10.15142/T3TD19}
}
```
