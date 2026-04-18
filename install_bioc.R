options(repos = BiocManager::repositories())

if (!requireNamespace("BiocManager", quietly = TRUE)) {
    install.packages("BiocManager")
}

BiocManager::install(
  c(
    "XVector",
    "SparseArray",
    "DelayedArray",
    "SummarizedExperiment",
    "cytolib",
    "flowCore",
    "ExperimentHub",
    "AnnotationHub",
    "HDCytoData"
  ),
  ask = FALSE,
  update = FALSE
)
