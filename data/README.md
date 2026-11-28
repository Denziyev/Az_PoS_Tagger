# Data

`az_pos.txt` — 1,510 sentences, 20,438 tokens (after splitting punctuation), 13 tags.
License: see [LICENSE-DATA](LICENSE-DATA).

## Format

Each token is written as `word/TAG` and tokens are separated by spaces. When loading, tokens such as
`1501-ci/Say` are split into `1501`, `-`, `ci`; punctuation always receives the tag `Durğu_işarəsi`.

## Tagset

| Tag | Part of speech | Tokens |
|---|---|---|
| Isim | noun | 7,403 |
| Fel | verb | 3,542 |
| Durğu_işarəsi | punctuation | 3,266 |
| Əvəzlik | pronoun | 1,710 |
| Sifət | adjective | 1,219 |
| Zərf | adverb | 896 |
| Bağlayıcı | conjunction | 809 |
| Say | numeral | 649 |
| Ədat | particle | 418 |
| Qoşma | postposition | 305 |
| Hissəcik | auxiliary particle | 136 |
| Modal | modal word | 50 |
| Nida | interjection | 35 |

Annotation notes: `var` (existence) is tagged as a verb, `elə` used as an intensifier as a particle,
and temporal words such as `sabah`, `dünən`, `axşam` used adverbially as adverbs.
