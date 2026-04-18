#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(HDCytoData)
  library(ExperimentHub)
  library(flowCore)
  library(SummarizedExperiment)
})

# ------------------------------------------------------------
# Output file
# ------------------------------------------------------------
OUT_CSV <- "/mnt/scratch/gn2301/HDCyto/hdcytodata_metadata.csv"

# ------------------------------------------------------------
# Initialize hub
# ------------------------------------------------------------
eh <- ExperimentHub()
hd <- query(eh, "HDCytoData")

message("Found ", length(hd), " HDCytoData records")

# ------------------------------------------------------------
# Helper: infer modality
# ------------------------------------------------------------
infer_modality <- function(description, title, sourcetype) {
  text <- paste(description, title, sourcetype)
  if (grepl("CyTOF|mass cytometry|Mass cytometry", text, ignore.case = TRUE)) {
    return("CyTOF")
  }
  if (grepl("flow cytometry|flow", text, ignore.case = TRUE)) {
    return("Flow cytometry")
  }
  return("Unknown")
}

# ------------------------------------------------------------
# Collect metadata
# ------------------------------------------------------------
rows <- list()

for (id in names(hd)) {

  m <- mcols(hd[id])

  # Load object ONLY if needed for size info
  obj <- hd[[id]]

  # Number of samples
  n_samples <- NA
  n_cells <- NA

  if (inherits(obj, "flowSet")) {
    n_samples <- length(obj)
    # cell count: sum over samples (can be expensive but manageable here)
    n_cells <- sum(fsApply(obj, nrow))
  } else if (inherits(obj, "SummarizedExperiment")) {
    n_samples <- ncol(obj)
    n_cells <- nrow(obj)
  }

  modality <- infer_modality(
    description = m$description,
    title = m$title,
    sourcetype = m$sourcetype
  )

  rows[[id]] <- data.frame(
    dataset_id   = id,
    title        = m$title,
    description  = m$description,
    species      = m$species,
    taxonomy_id  = m$taxonomyid,
    data_class   = m$rdataclass,
    source_type  = m$sourcetype,
    source_url   = m$sourceurl,
    date_added   = m$rdatadateadded,
    modality     = modality,
    n_samples    = n_samples,
    n_cells      = n_cells,
    stringsAsFactors = FALSE
  )
}

# ------------------------------------------------------------
# Write CSV
# ------------------------------------------------------------
metadata_df <- do.call(rbind, rows)
dir.create(dirname(OUT_CSV), showWarnings = FALSE, recursive = TRUE)
write.csv(metadata_df, OUT_CSV, row.names = FALSE)

message("Metadata written to: ", OUT_CSV)
