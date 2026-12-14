# UVH-26 split and dataset-analysis review

## Frozen split cross-review for issue #25

The revised lists contain 1,719 train, 800 validation and 396 test frames. Together with both removal lists, they account for all 3,800 images in the subset manifest and on disk. The validation list matches the official validation sample. No filename, recorded view group or byte-identical JPEG crosses the three active splits.

The [all-pairs hits](../results/leak_audit/hits.json) and [review ledger](../data/splits/test_leak_review.csv) account for 30 removals among 124 flagged frames. The other 94 flagged frames remained in test. Four additional removals share a recorded view group with a flagged removal. Every reviewed partner is still in train or validation. A spot check agreed with three removal decisions (136842, 569132 and 955120) and two retention decisions (10678 and 606443). The retained pair for 984715 was difficult to verify because its partner is a dark frame. Residual leakage remains possible where the visual matcher misses a camera, and train and validation were outside the all-pairs check of the test set. [Split audit](SPLITS.md).

I ran `src/data/analyze_uvh26.py --root <repo>/data/uvh26` from a scratch directory and reconciled both COCO annotations and converted YOLO memberships against the frozen lists. Independent counts matched for boxes per class, images per class, summaries per split and the COCO area bins. The train, validation and test sets contain 20,507, 9,735 and 4,524 MV boxes, and 21,853, 10,413 and 4,839 ST boxes. Using bounding-box area instead of the stored COCO area changed the size bin of one test annotation in each label set. Use the stored COCO area for dataset summaries and the evaluator's bounding-box area for size-binned AP, and name the convention in each table.

The reviewed frame 863123 shows headlights in a dark scene, and its capture time is unverified. The dataset summary states that lighting conditions have not been systematically labeled. It reports the 396-image post-audit test list alongside the distinction that the camera-group JSON records the pre-audit count.

### Follow-up on the removal ledger

I reconciled all 128 verdict rows with the final split and the saved ORB hits. All 34 `same` verdicts match the removal list. The 94 `different` verdicts match the flagged frames still in test, and every recorded partner is still in train or validation. Every nonempty inlier count matches the saved score for that exact pair. A blank score means the recorded partner has no score in the ledger. Seven rows have blank scores, including three frames the scan flagged with a partner.

I checked all seven unscored pairs visually. Fixed landmarks support the `same` verdicts, including the four frames added through a view group. For example, the traffic island and storefronts match for 173085 and 720090, while 173817 and 926467 both show the bend and blue fence visible in 719346. Each of the four supplemental removals shares a recorded group with a flagged removal. Frame 984715 and its dark partner 863123 remain hard to compare by eye. This spot check supports the removals reviewed here and leaves the residual leakage limitations above in place.

## Original dHash review

PR #31 replaced the dHash splitter from PR #30 with the ORB-verified splitter.

Reviewed the scripts merged in [PR #30](https://github.com/Zikri809/PR-DA-Project/pull/30). Review of the frozen data requires the shared subset, the committed split lists, and the output of the final analysis run.

- The splitter preserves official validation and checks pairwise dHash distance across partitions after representative clustering. A clean hash audit shows there are no pairs within the configured distance. Camera identity can still recur when changes in viewpoint or scene content produce distant hashes.
- The camera report currently assigns `removed_train_pool_near_duplicates_of_official_val` after appending all removals. A train/test duplicate removal can increase that field. Use `cross_split_near_duplicate_images_removed` for the combined total and verify cause-specific counts before quoting them.
- The analysis counts all COCO annotations and uses the annotation's stored area. YOLO conversion filters crowd annotations and drops boxes with nonpositive dimensions, while evaluation uses the area of the converted bounding box. Check whether these differences affect the frozen subset and identify the source of each published count.
- The splitter uses JPEGs found on disk and only checks that the manifest exists. The analysis skips listed names missing from its annotation index. Before freezing, reconcile each split against the manifest and both annotation files to catch stale images or incomplete input.

## Smoke-sample verification

I ran both label conversions and the data analysis on the separate smoke sample. It contained 102 training, 32 validation, and 26 test frames. Independently recomputing the hashes found zero cross-split pairs within the configured distance of 8 bits. The analysis and converted labels agreed on the total number of boxes for each label set, with 1,936 MV boxes and 2,037 ST boxes. One ST annotation changed area bin when I used its bounding-box area instead of the stored COCO area. Repeat these checks on the frozen subset before publishing dataset counts.
