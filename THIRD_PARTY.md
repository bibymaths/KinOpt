# Third-party material

KinOpt itself is licensed under BSD-3-Clause ([`LICENSE`](LICENSE)); its documentation under CC BY 4.0
([`LICENSE-docs.md`](LICENSE-docs.md)). This file lists material from others that is part of, or used by, this
repository.

## PKV Sans (wordmark outlines)

The wordmarks in `docs/assets/brand/` contain letter shapes outlined from **PKV Sans Bold**, a font of
PhosKinTime-Vis built from **Noto Sans** Bold, Copyright 2022 The Noto Project Authors
(https://github.com/notofonts/latin-greek-cyrillic). Noto Sans and PKV Sans are licensed under the SIL Open Font
License, Version 1.1 (text below). The font file itself is not distributed with KinOpt.

## phoskintime-vis design tokens (kinopt-app)

`kinopt/app/static/app.css` contains the design tokens and base styles of phoskintime-vis (`src/app.css`), and the
app's layout follows phoskintime-vis's top bar and sidebar. phoskintime-vis is Copyright (c) 2026, BioVisForge,
licensed under BSD-3-Clause (same terms as KinOpt's [`LICENSE`](LICENSE): redistribution with the copyright notice,
the conditions and the disclaimer; no endorsement by the copyright holder's name).

## Documentation site (loaded from a CDN, not distributed)

| Library | Version | License | Used for |
|---|---|---|---|
| KaTeX | 0.16.0 | MIT | Mathematics in the documentation |
| Mermaid | 10 | MIT | Diagrams in the documentation |

The site is built with Zensical (MIT), mkdocstrings and pymdown-extensions (build tools). The published site
contains the Zensical theme's assets, including the Lucide icons (ISC) and Font Awesome Free icons (icons CC BY 4.0,
fonts SIL OFL 1.1, code MIT), under their own licenses as noted in the site files.

## Python dependencies (installed separately, not distributed)

KinOpt's runtime dependencies are installed by Pixi (`pixi.toml`) or pip (`pyproject.toml`); none is bundled.
Versions as resolved in `pixi.lock` (0.10.0; PyArrow from 0.11.0):

| Package | Version | License |
|---|---|---|
| NumPy | 2.4.6 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) |
| pandas | 3.0.3 | BSD-3-Clause |
| SciPy | 1.17.1 | BSD-3-Clause |
| scikit-learn | 1.8.0 | BSD-3-Clause |
| statsmodels | 0.14.6 | BSD-3-Clause |
| JAX / jaxlib | 0.9.2 | Apache-2.0 |
| JAXopt | 0.8.4 | Apache-2.0 |
| Matplotlib | 3.10.9 | Matplotlib License (PSF-based) |
| seaborn | 0.13.2 | BSD-3-Clause |
| Plotly | 6.6.0 | MIT |
| openpyxl | 3.1.5 | MIT |
| adjustText | 1.3.0 | MIT |
| joblib | 1.5.3 | BSD-3-Clause |
| PyArrow | 24.0.0 | Apache-2.0 (run-bundle tables in Parquet, from 0.11.0) |

The development, documentation and visualization environments in `pixi.toml` add further tools under their own
licenses.

## SIL Open Font License 1.1

```
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```
