# What changes in Frag3 validation?

The tested public input for PHerc. Paris 1, fragment 34 is consistent with the **88 keV scan sampled in the 54 keV surface coordinate frame**. Both acquisitions have 3.24 µm voxels, but their origins and poses differ. Changing an energy label in a file name cannot move the material. The repair resamples the 54 keV acquisition in its own frame and writes an alternative validation input.

**Follow-up, 13 December 2026 (CET).** The [submitted version of these results](https://github.com/AmfixXx/vesuvius-fragment-registration/blob/104f1ea0fad5a5ce073efcbadc19ac481aef30eb/RESULTS.md) is preserved. Two checks were completed after submission. Changing the scan while keeping the integer sampling rule gives an AUC of **0.7091**. A separate diagnostic replay now matches the decoded values in **all 35 public PNG layers**. The original comparison and its exceptions remain below.

## Frozen-model experiment

One open fragment, 3,698 overlapping windows and 3,952,640 unique evaluated pixels. Coverage was 94.005% of the supplied mask. The positive fraction was 13.43%. The published model, patch positions, targets, masks and combination rule stayed fixed. The reconstruction routines never consume labels.

| Input | ROC AUC | Average precision | FPR at 80% recall | Short paths joined |
| --- | ---: | ---: | ---: | ---: |
| Original validation inputs | 0.5573 | 0.1859 | 0.8018 | 437/1244 |
| Controlled 54 keV PPM + Zarr route | 0.7091 | 0.3126 | 0.5557 | 674/1244 |
| Registered 65-plane TIFF route | 0.7523 | 0.3985 | 0.4754 | 586/1244 |

![Comparison of both repairs with the original validation input, including the adverse short-path result](comparison.svg)

The controlled route uses scan 20230215142309 at the same integer UV and signed depth coordinates. It retains the high byte before trilinear interpolation and caps the result at 200. It uses explicit zero fill for unsupported positions. The TIFF route also changes spatial averaging and depth sampling. Its additional AUC gain of 0.0432 cannot be attributed to a single one of those changes.

These scores are pixel-level measurements for the pinned subset. Use a separate reporting column for each input version. The threshold is chosen per map to measure a point on the ROC curve. A fixed operating threshold will have different recall. As one check, at the same score cutoff of 0.27294, the original, controlled and TIFF routes respectively gave recalls of 0.291, 0.657 and 0.606 with false positive rates of 0.174, 0.350 and 0.242.

In a paired spatial bootstrap over 52 occupied 320-pixel blocks, 599 resamples, 4,096 score bins, the approximate central 95% intervals for the TIFF route minus the original were AUC [+0.123, +0.282], AP [+0.135, +0.295] and FPR [−0.453, −0.212]. For the controlled route minus the original they were AUC [+0.066, +0.250], AP [+0.054, +0.205] and FPR [−0.398, −0.107]. These intervals describe sensitivity to spatial sampling within one fragment. They cannot establish generalization across manuscripts.

**Adverse result.** At matched 80% recall both repairs led to more connected short paths between different labelled components. This diagnostic samples horizontal and vertical segments of length 10, 20 and 40 pixels on a 3-pixel grid. It counts fully positive paths whose endpoints belong to different 8-connected components. The paths are dependent and do not count letters. Pixel ranking improved, but character separation remains unresolved.

## Provenance checks

- The [first native record](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/volumes/20230212182547/meta.json) gives 88 keV for 20230212182547, XYZ 6108 × 1644 × 6650. The [second](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/volumes/20230215142309/meta.json) gives 54 keV for 20230215142309, XYZ 6312 × 1440 × 6656. Matching Zarr level-0 dimensions independently gives the same mapping. Overlapping native TIFF and Zarr data at three slice indices per scan agreed in all 8,798,208 comparison voxels.
- [Historical volume constants](https://github.com/jrudolph/vesuvius-gui/blob/563664fb3fab486c6156e764ff646c5b4b22f697/src/model.rs#L74-L105) list the two IDs in reverse for Frag3. The other six entries for Frag1, Frag2 and Frag4 agree with native metadata. [Stabia](https://github.com/spelufo/stabia/blob/576acc4802a3b0e84f67fc96dec65e6b29112df6/src/core/scans/fragments.jl#L7-L14) follows the native records. [HercUeNet](https://github.com/jeff-j-chen/HercUeNet/blob/9831e7930bbe0f8c899aaa130f2bbd9eff795110/assemble_training_segments.py#L374-L388) already describes an affine registration for 88 keV. The contribution here is a tested, layout-preserving repair and a reproducible connection to a specific validation pack. Registration of the two scans has prior art.
- Public PNG layers 20–43 and the pinned Frag3 patch array agreed exactly after clipping to 200 at all **94,863,360 unique scalar positions**, including all 363,528,192 repeated patch values. Before clipping there were 263,117 differences. The binary mask and labels agreed at threshold >127. The layer comparison also matched all covered intensity samples in the Frag1 training and Frag4 validation controls after clipping.
- A numerical replay of the [July integer UVW convention](https://github.com/jrudolph/vesuvius-gui/blob/a24924b6dfa3b0d3c330e94b56555eed5c8bc7a5/src/volume/ppmvolume.rs#L73-L99) reproduced 869,283/869,283 supported PNG samples on the 28 identification fields using 88 keV without transferring the PPM. Apply truncation toward zero separately in U, V and signed depth, retain the high byte before trilinear interpolation, then truncate the result. Rounding depth instead gave 53.69% agreement. The [later code](https://github.com/jrudolph/vesuvius-gui/commit/ba75f2ce43365207c0d0f922368989a12143b924) enabled bilinear UV sampling.

### Small online cross-check

The [one-command check](README.md#check-the-provenance-in-about-33-mb) uses the first validation patch in array order whose central 24 × 24 sites fit inside one shared 128³ block address across all 24 integer depths, with nonzero PPM positions, support in both grids and Z below 4,096. This geometric selection was made after the full replay, without using intensity, ink labels or model predictions. It is a reproducibility sample of the known problem.

Patch 33,613, with XY bounds [1600, 1664) × [1056, 1120), meets this rule. Its central sites use Zarr key `31/5/37` (ZYX). PNG layers 20, 32 and 43 match the entire 64 × 64 patch at those depths after clipping to 200, with **0 differences in 12,288 values**. The following comparisons use the central square only. The same untransferred PPM is applied to each scan.

| Acquisition and depth conversion | Differences against the capped 24-layer validation array | Differences against the three uncapped PNG layers |
| --- | ---: | ---: |
| 88 keV, truncate toward zero | 0 / 13,824 | 0 / 1,728 |
| 88 keV, nearest integer | 6,223 / 13,823 | 508 / 1,727 |
| 54 keV, truncate toward zero | 13,485 / 13,824 | 1,682 / 1,728 |
| 54 keV, nearest integer | 13,469 / 13,823 | 1,683 / 1,727 |

One position at layer 43 in the rounding control requires a voxel from the neighboring block. It is excluded from the rounded results for both energies. The integer-truncation test has complete support. These numbers measure reproduction of the distributed inputs, not ink detection performance.

### Initial result at submission

In the first extended replay **94,755,225 of 94,817,078** supported values under the validation windows agreed with the raw PNGs (99.935%). The denominator excludes 2,827 unsupported samples and 43,455 samples whose interpolation touched the incomplete native 88 keV TIFF at Z = 4119. There were 61,853 differences before clipping. This initial replay used the native volume bounds.

### Follow-up across the complete images

After examining the exceptions, I tested two boundary conventions. The target comprises every decoded 8-bit value of layers 15–49, before the patch cap of 200. Each layer is 3,115 rows by 2,150 columns.

| Numerical rule for the 88 keV replay | Differing values across all 35 layers | Of those, inside native interpolation support |
| --- | ---: | ---: |
| Native bounds and explicit zero outside support | 238,910 | 224,721 |
| Limit reads to complete 64-voxel blocks and interpolate against zero at their outer edge | 14,189 | 0 |
| Also preserve signed fractions below Z = 0 and clamp integer addresses independently | **0** | **0** |

**234,403,750 / 234,403,750 decoded pixel values agree.** The [local replay command](README.md#5-reproduce-all-35-layer-checksums-locally) tests all three rules, including UV windows whose entire depth range lies below the first slice. The [35 aggregate SHA-256 pairs](replay.csv) hash each decoded, row-major uint8 array. This result concerns numerical reproduction of the distributed rasters, including zeros and boundary artifacts. The file compression and metadata are outside the comparison.

- The simulated complete-block extents are ZYX = 6,592 × 1,600 × 6,080. For a negative z, split z into a truncation-toward-zero integer and a signed fractional part. Use max(0, integer) and max(0, integer + 1) as the two slice indices. Keep the signed fraction in the blend and saturate the final byte. The repair paths never use this behavior.
- Of the full grid, 147,017,345 positions have native interpolation support without the suspect page, 66,800 involve Z = 4119, and 87,319,605 are outside support or background. For missing 88 keV Zarr blocks I used native TIFF byte ranges. Page 4119 has an incomplete directory and a zeroed tail. The affected samples use its intact leading rows only. Excluding that page and all background still leaves zero differences on the 147,017,345 supported positions. The same holds for the original 94,817,078-position subset.
- These rules were selected **after** inspecting mismatches. They explain the released values, including the original 61,853 exceptions. They do not establish which executable or command created the historical files, who ran it, or whether every intermediate file came from the same copy. No unsupported position is treated as a physical measurement.

## Independent cross-check on a common area

A separate experiment used matched grids, identical floating-point trilinear sampling and a CT-only affine transform fitted on 14 fields before identifying the exact historical sampling convention. Within 2,088 common tiles, 1,216,352 pixels remained after excluding the neighborhoods of all 28 registration fields. Displacing the surface in either energy produced similar losses.

| Raw scan | Displaced AUC | Aligned AUC | Displaced FPR at 80% | Aligned FPR at 80% |
| --- | ---: | ---: | ---: | ---: |
| 54 keV | 0.5809 | 0.7555 | 0.7308 | 0.4689 |
| 88 keV | 0.5807 | 0.7544 | 0.7364 | 0.4248 |

These are separate sensitivity measurements on a smaller mask, not the output of the two repair commands. They support a geometry effect in both acquisitions. They do not prove equal performance at the two energies.

## Verification details

Validation used the upstream v8-in Gaussian kernel, normalized to unit peak, accumulated and divided by window count. Probabilities were stored at half precision before combining. AUC and AP use exact score ties. The optional evaluator independently reproduced the three sets of point estimates from the saved model outputs.

The full TIFF-based array was checked against a separately prepared reference across all 4,251,549,696 values. All 39,551 unrelated patch entries remained byte-identical. The direct PPM + Zarr route matched a separate tiled reconstruction at all 363,528,192 Frag3 array positions. Its 94,861,918 physically supported samples leave 1,442 unsupported positions, which are zero and are counted explicitly. This controlled route changes only the acquisition relative to the integer-grid sampling hypothesis. The quick route also changes resampling.

Expected SHA-256 digests with the versions in [README](README.md) include the NumPy file header for NPY artifacts.

| Artifact | SHA-256 |
| --- | --- |
| Original val_images.npy | `fb8f9dfe314ec488911d91eacff9295dff273cab5019c3f37bc2e45e4a6c7d4b` |
| Unique covered samples in layer, row, column order | `11503c67f4a9f132e1de2329c248426118273e547b90276abd76b77f65ee436a` |
| Quick segment | `587a913c1bab964be65cf3ac3ba2de9105e9df9c1df3ba68578a2b094e172b0d` |
| Quick full validation array | `47fa558394bdbe92cfbd92f9640fc9abe8df9ce2760c85b68883e47e18ad1a53` |
| Controlled segment | `188064bfeaf0a3c1e24dd45207afddd68a050103fdbe261fc9a892a97029174d` |

All observations concern open fragments. Data source credit and license links are in the [README](README.md).
