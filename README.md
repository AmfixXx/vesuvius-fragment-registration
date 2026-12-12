# Registration correction for open Herculaneum fragments

This tool rebuilds CT inputs for the **Frag3 validation segment** of the public v8-in patch pack. It keeps every window, label, mask and split in place. The practical fix uses the CT scan that belongs to the published surface. It also checks CT correspondence on disjoint sites before and after a global translation.

On PHerc. Paris 1, fragment 34 (EduceLab-Scrolls), the same frozen detector scored **0.5573 → 0.7523 ROC AUC** and **0.1859 → 0.3985 average precision** with the 65-plane TIFF route. Changing the scan under the integer sampling convention alone gave **0.7091 ROC AUC**. Both repairs increased the number of short paths joining separate labelled components. [Measurements, provenance, independent controls and limitations](RESULTS.md).

![Frozen v8-in on 3,952,640 evaluated pixels. Higher AUC and average precision, lower false positive rates at matched recall, more short paths joined.](comparison.svg)

**Follow-up to the [original results](https://github.com/AmfixXx/vesuvius-fragment-registration/blob/104f1ea0fad5a5ce073efcbadc19ac481aef30eb/RESULTS.md).** The diagnostic replay now matches **234,403,750 of 234,403,750** decoded pixel values across all 35 public layers, including background and edge effects. [Boundary rules, exclusions and the earlier 99.935% result](RESULTS.md#initial-result-at-submission) · [Per-layer checksums](replay.csv) · [Run the full diagnostic](#5-reproduce-all-35-layer-checksums-locally). No raster data are included.

Frag3 is a validation segment in the pinned release. Changing its inputs creates a **separate evaluation condition**. Always report the original score alongside it. No change to training data, improvement on closed scrolls or new reading is claimed.

## Check the provenance in about 33 MB

After [installing the dependencies](#get-started), one command checks a small example directly against the public sources. No GPU, local scan mirror or model is required. Review the [EduceLab data terms](https://dl.ash2txt.org/LICENSE.txt) and the [validation pack license](https://huggingface.co/datasets/YoussefMoNader/ink-8um-v8-patchpack) before running it.

```bash
python quickcheck.py --fetch
```

This optional verification command reads **32,797,417 bytes** in 15 HTTPS requests, excluding redirects and headers. All responses are checked against pinned SHA-256 values in memory. It reads only two short ranges each from a 1.92 GB PPM and a 4.25 GB NumPy file. It also checks acquisition metadata, Zarr headers, one block from each scan, the validation layout and three PNG layers. It does not save images or upload local files. If a server ignores byte ranges or the source changes, the check stops. Without `--fetch`, it prints help.

Expected results on patch 33,613 (zero-based) include **0 / 13,824** differences between the 88 keV replay and the validation pack, **13,485 / 13,824** for the 54 keV countercheck and **6,223 / 13,823** for rounded 88 keV depth. The 54 keV input should differ from the original pack because the purpose of that route is to correct the scan selection. [Sampling rule and denominators](RESULTS.md#small-online-cross-check). Use the [full replay](#5-reproduce-all-35-layer-checksums-locally) for the complete images.

## Get started

Use Python 3.12 with a fresh environment. The repair runs on CPU and has no network client.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
```

The tests use only synthetic arrays. For real data, obtain the following under the providers' terms and keep the data local.

- In `pack/`, place `segments.json`, `val_images.npy` and `val_xyxys.npy` from [YoussefMoNader/ink-8um-v8-patchpack, d67b1c1](https://huggingface.co/datasets/YoussefMoNader/ink-8um-v8-patchpack/tree/d67b1c1548ef93df9e00e804870f89127817f4c5). Only the optional scoring step needs `val_gt/Frag3_mask.png` and `val_gt/Frag3_inklabels.png`. There is no need to download the training array.
- For the simplest fix, place the files `00.tif` through `64.tif` from the [Frag3 registered surface volume](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/working/54keV_exposed_surface/surface_volume/) in `surface/`. The native grid is 7606 rows by 5249 columns. These are planes through the exposed face at 54 keV. Check identity, extent, depth direction and physical step before substituting a source.

Use new output directories. The scripts do not replace the input array.

### 1. Quick repair from TIFF

```bash
python ct_pair.py --pack pack --source surface --segment Frag3 --output quick --rebuild segment --confirm-registered-source
```

This writes `quick/Frag3_images.npy` (3,698 × 64 × 64 × 24, uint8), `summary.json` and site diagnostics. The original patch order and 0–200 clipping are preserved. An area filter downsamples each native XY plane. Linear depth interpolation uses index 32 + 2.37 × (j − 12), j = 0…23. The 2.37 step is an empirical approximation from comparing Frag4 CT inputs. It is not the physical voxel-size ratio.

To create a complete replacement validation input for a local experiment, run the same command with `--output alternative --rebuild full`. This writes a 4.25 GB `alternative/val_images.npy` with unrelated patches copied unchanged. Use this file in place of the image array only in a **separate local copy** of the pack. Preserve all original paths for coordinates, segment metadata and targets. Never combine both versions as independent validation examples.

To run just the CT check, omit both `--rebuild` and `--confirm-registered-source`. Multiple local directories may be given after `--source` if the 65 layers are split. The check uses high-pass normalized cross-correlation with XY search, depth search and possible reversal. A single global shift can miss local changes in the normal and the sheet. No shift is applied to labels or to pixels. The two reconstruction paths both resample the source instead.

### 2. Controlled repair from raw PPM and Zarr

Use this route to change the scan ID while preserving the original numerical sampling convention. It requires more local data. Obtain the [54 keV per-pixel map](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/working/54keV_exposed_surface/result.ppm), [native acquisition metadata](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/volumes/20230215142309/meta.json) and [level 0 of the 54 keV Zarr](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/volumes_zarr/54keV_3.24um_.zarr/0/). Keep the Zarr keys relative to `level0/`, including `.zarray`.

```bash
python render_fragment.py --ppm result.ppm --meta meta.json --zarr level0 --mode plan --output plan
python render_fragment.py --ppm result.ppm --meta meta.json --zarr level0 --pack pack --output controlled --mode segment
```

Planning reads the metadata and PPM only. It writes the 3,795 required Zarr block keys to `plan/chunks.txt`. Obtain those blocks before running the second command. Multiple roots are supported. Missing blocks, conflicting copies, a mismatched PPM digest, the wrong volume identifier, unexpected dimensions or an inconsistent energy stop the run. The guard checks metadata and geometry. Use trusted block sources.

The output has the same layout as the quick repair. Use `--mode full` in a fresh directory to preserve all other validation segments. Both routes require a fresh output filename. The controlled path is specific to the indicated open fragment. It uses no IR or ink targets.

### 3. Reproduce the input comparison

Place the [public rescaled PNGs](https://dl.ash2txt.org/community-uploads/jrudolph/rescaled-fragments/train_scrolls/Frag3/layers/) numbered 20 through 43 under `layers/`.

```bash
python evidence.py --pack pack --layers layers
```

The result should show 94,863,360 unique scalar samples and zero mismatches after clipping. It also checks overlap consistency in the original pack. This step requires neither the CT volume nor a model.

### 4. Optional frozen-detector evaluation

Use a trusted local copy of [v8-in, d89166b](https://huggingface.co/YoussefMoNader/ink-8um-v8in/tree/d89166b41a3f5fad7749b3d7c0fdd1bd3695d844), including its own `ink8um` package, `config.json` and `model.safetensors` in `model/`. Install the upstream inference dependencies and scikit-learn in the same environment. The command below uses a CUDA-enabled PyTorch build. Run it from the project directory with the trusted upstream package importable.

```bash
PYTHONPATH=model python evidence.py --pack pack --model-dir model --segment quick/Frag3_images.npy controlled/Frag3_images.npy
```

For PowerShell set `$env:PYTHONPATH = "model"` first, then run the command beginning with `python`. The output contains aggregate metrics for the original followed by alternatives in argument order. Use segment arrays, not full replacement arrays, for this command. The experiment used Torch 2.11.0+cu128, safetensors 0.8.0, huggingface-hub 0.36.0 and scikit-learn 1.10.0. Small numerical differences are possible across GPU builds.

### 5. Reproduce all 35 layer checksums locally

This optional CPU diagnostic deliberately samples the **88 keV** acquisition at the untransferred **54 keV** surface. Keep this experiment separate from both repair routes. It writes only a block list, summary counts and optional hashes. It does not generate a replacement dataset.

Use the same `result.ppm` as in step 2. For this test only, obtain the [88 keV metadata](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/volumes/20230212182547/meta.json), [88 keV level-0 Zarr](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/volumes_zarr/88keV_3.24um_.zarr/0/) and **15.png through 49.png** from the [public layers directory](https://dl.ash2txt.org/community-uploads/jrudolph/rescaled-fragments/train_scrolls/Frag3/layers/). The planning command needs only the PPM, metadata and `level88/.zarray`.

```bash
python replay_frag3.py --ppm result.ppm --meta meta88.json --zarr level88 --plan plan88
python replay_frag3.py --ppm result.ppm --meta meta88.json --zarr level88 --tiffs native88 --layers layers --pack pack --csv observed.csv
```

- The plan lists 3,752 keys in `plan88/chunks.txt`. Preserve the relative paths of available Zarr blocks. For missing keys use [native 88 keV TIFFs](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/volumes/20230212182547/) named `0000.tif` etc. in `native88/`. Key `z/y/x` needs slices 128z through min(128z + 127, 6649). Native slices can also supply every key if only the Zarr metadata is local.
- For a partial local mirror, `--restored DIR` accepts trusted, uncompressed, C-order little-endian uint16 blocks at `DIR/z/y/x.npy`, shape 128³, with zeros beyond the native volume. The lookup order is Zarr, reblocked native data, then local TIFF. Missing data raises an error. Our full run used 2,434 Zarr blocks and 1,318 blocks reassembled from native TIFF byte ranges. The local TIFF reader was checked separately on three intact pages and the known damaged page. No remote access is built into the script.
- Page 4119 has a known incomplete TIFF directory. The reader permits the recorded damaged file by SHA-256 only, restricts access to the first 1,024 rows, and counts **all** interpolations touching that slice separately, regardless of source. Use the clean counts for the physical support check.
- Omit `--pack pack` to skip the original validation subset. The full-grid diagnostic needs no labels, IR, model or GPU. The script compares against [replay.csv](replay.csv) and exits nonzero on any mismatch. The CSV hashes cover decoded uint8 intensities in row-major order.

The expected discrepancies are **238,910 → 14,189 → 0** for the three successive rules described in [RESULTS](RESULTS.md#follow-up-across-the-complete-images). The exact match includes background. The separate clean subset has 147,017,345 samples. No edge convention here is evidence for material beyond the scan.

## Data attribution and scope

Data used to test this software came from **EduceLab-Scrolls**, copyright EduceLab/The University of Kentucky. See Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023), [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). Thanks to the Vesuvius Challenge community, the rescaled fragment contributors and Youssef M. Nader for the published resources.

The [MIT license](LICENSE) covers this project's code and documentation. No scans, labels, papyrus images, predictions, weights or transcriptions are distributed. Respect the separate [Vesuvius Challenge data terms](https://dl.ash2txt.org/LICENSE.txt) and upstream licenses, including CC BY-NC 4.0 for the patch pack. Do not redistribute rebuilt arrays. This independent project was developed with AI assistance.
