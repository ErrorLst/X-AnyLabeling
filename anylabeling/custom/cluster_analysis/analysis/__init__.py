"""Pure numpy/scipy algorithms of the dataset cluster analysis.

Modules:

* `vectors` - normalization, chunked kNN, PCA whitening, silhouette;
* `duplicates` - duplicate/near duplicate groups;
* `outliers` - class centroid distance and kNN consistency;
* `clustering` - k-means, agglomerative, cluster metrics;
* `summary` - health score, recommendations and dataset warnings.

Nothing in this package imports Qt or onnxruntime.
"""
