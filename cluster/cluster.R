#!/usr/bin/env Rscript
# Partition metrics (R/poem) for omnibenchmark.
#
# Implementation notes
# --------------------
# - Compares predicted clusters against ground truth labels.
# - All metrics require >= 2 labels; returns NA otherwise.

suppressPackageStartupMessages({
  library(poem)
  library(jsonlite)
  library(data.table)
  library(obkit)
})

# Add or remove metrics here; must be valid for level = "dataset".
METRICS <- c(
  "ARI",
  "AMI",
  "FM",
  "VM",
  "EH",
  "EC"
)

args <- cli_schema("src/common/schema/CLUST_M.json") |>
  cli_outputs("cluster_metrics") |>
  cli_parse()
print_cmdline()
print_args(args)

pred <- fread(args$clusters_tsv, header = TRUE)
truth <- fread(args$rawdata_clusters_truth, header = TRUE)

merged <- merge(pred, truth, by = "cell_id", all = FALSE)

n_cells <- nrow(merged)
n_dropped <- nrow(pred) - n_cells
n_labels <- length(unique(merged$truths))

if (n_labels >= 2) {
  result_df <- getPartitionMetrics(
    true = merged$truths,
    pred = merged$cluster,
    metrics = METRICS,
    level = "dataset"
  )
  scores <- as.list(result_df[1, ])
  scores <- lapply(scores, as.numeric)
} else {
  scores <- setNames(as.list(rep(NA_real_, length(METRICS))), METRICS)
}

result <- c(
  list(n_cells = n_cells, n_labels = n_labels, n_dropped = n_dropped),
  scores
)
out <- args$outputs[["cluster_metrics"]]
writeLines(toJSON(result, auto_unbox = TRUE, pretty = TRUE), out)
