#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(HDCytoData)
  library(ExperimentHub)
  library(flowCore)
})

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
OUT_BASE <- "/mnt/scratch/gn2301/HDCyto"
dir.create(OUT_BASE, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------
# Initialize ExperimentHub and query HDCytoData
# ------------------------------------------------------------------
eh <- ExperimentHub()
hd <- query(eh, "HDCytoData")

message("Found ", length(hd), " HDCytoData records")

# ------------------------------------------------------------------
# Helper function: safe directory name
# ------------------------------------------------------------------
safe_name <- function(x) {
  gsub("[^A-Za-z0-9_\\-]", "_", x)
}

# ------------------------------------------------------------------
# Main loop over datasets
# ------------------------------------------------------------------
for (id in names(hd)) {

  message("Processing dataset: ", id)

  # Load dataset (lazy download handled by ExperimentHub)
  obj <- hd[[id]]

  # Dataset-specific output directory
  ds_dir <- file.path(OUT_BASE, id)
  dir.create(ds_dir, showWarnings = FALSE, recursive = TRUE)

  # --------------------------------------------------------------
  # Case 1: flowSet  → export FCS files
  # --------------------------------------------------------------
  if (inherits(obj, "flowSet")) {

    message("  Type: flowSet (exporting FCS files)")

    for (i in seq_along(obj)) {
      ff <- obj[[i]]

      sample_name <- paste0(id, "_sample", i, ".fcs")
      out_file <- file.path(ds_dir, sample_name)

      write.FCS(ff, filename = out_file)
    }

  # --------------------------------------------------------------
  # Case 2: SummarizedExperiment → save as RDS
  # --------------------------------------------------------------
  } else if (inherits(obj, "SummarizedExperiment")) {

    message("  Type: SummarizedExperiment (saving RDS)")

    out_file <- file.path(ds_dir, paste0(id, ".rds"))
    saveRDS(obj, out_file)

  # --------------------------------------------------------------
  # Unknown object type
  # --------------------------------------------------------------
  } else {

    warning("  Unknown object type for ", id, ": ", class(obj))

  }
}

message("All HDCytoData datasets processed successfully.")
