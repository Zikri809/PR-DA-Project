# UVH-26 split and dataset-analysis review

Status: this review covers the dHash splitter from PR #30. PR #31 replaced it with the ORB-verified splitter and froze the split. See [SPLITS.md](SPLITS.md) for the current method.

Reviewed the scripts merged in [PR #30](https://github.com/Zikri809/PR-DA-Project/pull/30). Review of the frozen data requires the shared subset, the committed split lists, and the output of the final analysis run.

- The splitter preserves official validation and checks pairwise dHash distance across partitions after representative clustering. A clean hash audit shows there are no pairs within the configured distance. Camera identity can still recur when changes in viewpoint or scene content produce distant hashes.
- The camera report currently assigns `removed_train_pool_near_duplicates_of_official_val` after appending all removals. A train/test duplicate removal can increase that field. Use `cross_split_near_duplicate_images_removed` for the combined total and verify cause-specific counts before quoting them.
- The analysis counts all COCO annotations and uses the annotation's stored area. YOLO conversion filters crowd annotations and drops boxes with nonpositive dimensions, while evaluation uses the area of the converted bounding box. Check whether these differences affect the frozen subset and identify the source of each published count.
- The splitter uses JPEGs found on disk and only checks that the manifest exists. The analysis skips listed names missing from its annotation index. Before freezing, reconcile each split against the manifest and both annotation files to catch stale images or incomplete input.

## Smoke-sample verification

I ran both label conversions and the data analysis on the separate smoke sample. It contained 102 training, 32 validation, and 26 test frames. Independently recomputing the hashes found zero cross-split pairs within the configured distance of 8 bits. The analysis and converted labels agreed on the total number of boxes for each label set, with 1,936 MV boxes and 2,037 ST boxes. One ST annotation changed area bin when I used its bounding-box area instead of the stored COCO area. Repeat these checks on the frozen subset before publishing dataset counts.
