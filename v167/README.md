# v1.67 — Vision readings with edition-assisted correction

## نتیجه برای نستعلیق فارسی

روی ۴۳ خط بازسازی‌شده، خطای نویسه به ۷٫۵۷٪ رسید. روی ۱۷ خط دیگر ۴٫۷۸٪ بود.
این آزمایش از مدل بینایی و متن‌های گنجور کمک گرفت. معیار کلمه روی ۴۳ خط ۲۹٫۴۱٪ خطا داشت.
این اعداد روی داده‌های توسعه به دست آمده‌اند. برای نسخه‌های خطی تازه باید دوباره ارزیابی کرد.

برای بازسازی آفلاین، پوشهٔ خصوصی خوانش‌ها را بیرون از مخزن نگه دارید.
دستور بخش «Offline replay» را از ریشهٔ مخزن اجرا کنید. فایل اصلی آرشیو نسخهٔ ۱٫۱۷ برای
محاسبهٔ نرخ خطا لازم است. برای بازسازی خودِ خروجی، گزینهٔ `--kit` را می‌توانید حذف کنید.

## Evaluation

| Reading or policy | 43 lines, errors / 2258 | CER | Extra 17, errors / 836 | All 60, errors / 3094 |
|---|---:|---:|---:|---:|
| v1.17 frozen HTR | 732 | 32.42% | 235 | 967 |
| Public HPMD, CPU greedy | 966 | 42.78% | 325 | 1291 |
| v1.59 lexical, previously reported | 273 | 12.09% | — | — |
| Ink reading | 211 | 9.34% | 43 | 254 |
| Context reading | 205 | 9.08% | 42 | 247 |
| Historical spelling reading | 181 | 8.02% | 47 | 228 |
| Three-reading vote | 192 | 8.50% | 43 | 235 |
| Edition-assisted reading | 177 | 7.84% | 49 | 226 |
| **Guided reading with unanimous corrections** | **171** | **7.57%** | **40** | **211** |

The target is strictly under 10% CER, at most 225 edits on 2,258 characters. The final method had 145/493 word errors (29.41%), versus 139/493 (28.19%) for the edition-assisted reading alone. Choose the output according to the metric. The extra 17 lines had 39/180 word errors (21.67%). The 60-line aggregate was 6.82% CER and 184/673 (27.34%) WER.

### Scope

The v1.17 dev100 manifest has 60 Nastaliq lines in seven groups. The five groups in `dev43` reproduce the five character totals in [v1.62](../v162/summary.json), along with 43 lines, 2,258 characters and 493 words. The exact v1.59 prediction IDs were unavailable. The 102-error difference is against the recorded baseline. A paired re-run requires the private v1.59 lexical predictions.

Both subsets are part of previously exposed development data. The choice of correction rule was exploratory. Readers had no evaluation references. Scoring used all lines in each declared subset. No held-out final test was performed. Shared works in Ganjoor, prior model training, use of literary context, and correlated readings of the same model limit generalization. Keep v1.59 as the CPU-only baseline. The new result requires vision inference or its cached readings.

### How it works

1. Read each line three ways, emphasizing the ink, classical Persian context and historical spelling. Preserve visible joins, marks, partial words and single-stroke ک.
2. Use the first reading to search the local Ganjoor edition by semi-global edit distance. Fold common visual variants for retrieval only. Skip short or distant matches. A fourth reader sees each image with its optional suggestion, which can be wrong. No reference is passed to the reader.
3. Align direct readings to the fourth string. Replace a character or insertion gap only where all three direct readings agree. Without an edition, align around the reading of minimum total edit distance and take a vote per slot.
4. Score normalized NFC text with ي/ى → ی, ك → ک and whitespace collapse, as in v1.59. Keep marks, spacing errors and ZWNJ in CER. Use edit distance on whitespace-delimited tokens for WER.

The recorded readings were produced by blind Codex vision agents in this session. The first reading was split across two readers for the original 43 lines. The historical reading included examples of possible literary sources. Ganjoor returned 57 suggestions for the 60 lines. The readers saw separate image packs and the guided reader also saw the suggestion map. The standalone CLI adapter uses equivalent prompt themes with batches of six images. New generations can differ with model, crop order and prompt. The CLI smoke test on synthetic images encountered HTTP 401. The numbers above came from locally scored, cached agent readings.

## Offline replay

From the repository root with Python 3.12, extract the private readings archive outside Git. Only RapidFuzz is required for replay. The `--kit` option reads the manifest and references directly from the original ZIP. Omit it to verify the prediction hash alone.

```bash
python -m pip install rapidfuzz==3.14.7
python v167/replay.py --readings ../readings \
  --kit ../MAKHZAN_v117_GPU_Training_Kit.zip --output ../rebuilt_predictions.jsonl
```

For your own cached readings use one JSONL object per line, with string fields `id` and `prediction`. The ID sets must match. The optional fourth reading must also cover every image, even when retrieval found no match.

```bash
python v167/consensus.py ../readings/{ink,context,historical}.jsonl \
  --guided ../readings/hinted.jsonl --output ../new_predictions.jsonl
python v167/benchmark.py --manifest ../data/dev100/manifest.jsonl \
  --references ../data/dev100_references.jsonl --subset dev43 ../new_predictions.jsonl
```

Use `extra17` or `nastaliq60` for the additional lines or the full Nastaliq subset. These named subsets require the v1.17 files with the recorded checksums. For a different dataset omit `--subset` and supply complete predictions and references for the entire manifest. References use `id` and `reference`. The benchmark also accepts v1.59 `word_visual_predictions.json` with its `lexical` field.

## New images

Install the lightweight dependencies and run the offline tests.

```bash
python -m pip install -r v167/requirements.txt
python -m unittest discover -s v167 -v
```

The optional `--codex` adapter uses your configured Codex CLI, model and account. It sends cropped images to that provider and, with `--ganjoor`, sends the retrieved text suggestions as well. Use only material authorized for that provider. Requests can consume quota. Pick a new private output directory. Set `--model` for a specific vision-capable model. Without Ganjoor the adapter produces the three-reading vote.

```bash
python v167/recognize.py --codex --image ../line.png --out ../one-line
python v167/recognize.py --codex --ganjoor ../ganjoor.s3db \
  --manifest ../data/dev100/manifest.jsonl --subset nastaliq60 --out ../new-run
```

Use one cropped line per image. Manifest rows need `id`, a relative `image` path and a manuscript `group` for reporting. Optional `sha256` image checksums are verified. No labels belong in the image manifest. For separate blind readers, generate a suggestion map from their first pass locally and give only that map and the cropped images to the fourth reader.

```bash
python v167/retrieve.py --ganjoor ../ganjoor.s3db --input ../readings/ink.jsonl --out ../hints.json
```

The local baseline requires numpy, CPU PyTorch and safetensors. It reproduces a separate HPMD greedy CTC run. The same pinned weights are required for checksum validation. Additional width, contrast and cropping trials did not approach the vision results.

```bash
python v167/recognize.py --hpmd ../recognition.safetensors --image ../line.png --out ../cpu-run
```

### Data sources

- [Ganjoor SQLite archive](https://github.com/silvergit/ganjoor_db/blob/master/ganjoor-s3db-910612.zip). The database checksum is in [summary.json](summary.json). The search loads the full edition into memory and can return text spanning adjacent works.
- [HPMD project](https://github.com/saeed5959/persian_handwritten_dataset) and [pinned recognition checkpoint](https://github.com/saeed5959/persian_handwritten_dataset/blob/0264ebe8db3abbb622e9c0f62d9a701c7a1a0307/WS_recognition/checkpoints/recognition.safetensors). Review the authors' license and collection terms.
- Keep manuscript images, references, OCR caches, edition text and third-party weights outside the public repository.
