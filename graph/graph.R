#!/usr/bin/env Rscript
# GRAPH_M: graph quality metrics (poem) for one kNN graph.
#
# Writes one flat JSON (n_cells, n_labels, n_dropped, then one key per metric);
# metrics are NA when the graph sees < 2 labels.
#
# - Reads KNN distances as CSR from HDF5 (cell_ids, data, indices, indptr).
# - Converts to a directed igraph for poem's getGraphMetrics.

suppressPackageStartupMessages({
  library(poem)
  library(rhdf5)
  library(Matrix)
  library(igraph)
  library(jsonlite)
  library(data.table)
  library(obkit)
})

# Add or remove metrics here; must be valid for level = "dataset".
METRICS <- c("SI", "ISI", "NP", "AMSP", "PWC", "NCE", "adhesion", "cohesion")

args <- cli_schema("src/common/schema/GRAPH_M.json") |>
  cli_outputs("graph_metrics_json") |>
  cli_parse()
print_cmdline()
print_args(args)

read_csr_h5 <- function(path) {
  cell_ids <- as.character(h5read(path, "cell_ids"))
  data <- as.numeric(h5read(path, "data"))
  indices <- as.integer(h5read(path, "indices")) + 1L # 0-indexed → 1-indexed
  indptr <- as.integer(h5read(path, "indptr"))
  n <- length(indptr) - 1L
  rows <- rep(seq_len(n), diff(indptr))
  mat <- sparseMatrix(i = rows, j = indices, x = data, dims = c(n, n))
  rownames(mat) <- colnames(mat) <- cell_ids
  mat
}

dist_mat <- read_csr_h5(args$neighbors_h5)
truth <- fread(args$rawdata_clusters_truth, header = TRUE)
idx <- match(rownames(dist_mat), truth$cell_id)
mask <- !is.na(idx)
labels <- truth$truths[idx[mask]]
if (!all(mask)) dist_mat <- dist_mat[mask, mask]
n_labels <- length(unique(labels))

scores <- setNames(as.list(rep(NA_real_, length(METRICS))), METRICS)
if (n_labels >= 2) {
  g <- graph_from_adjacency_matrix(dist_mat, mode = "directed", weighted = TRUE)
  res <- getGraphMetrics(g, labels = labels, metrics = METRICS, level = "dataset")
  scores <- lapply(setNames(METRICS, METRICS), function(m) as.numeric(res[1, m]))
}

result <- c(list(n_cells = sum(mask), n_labels = n_labels, n_dropped = sum(!mask)), scores)
out <- args$outputs[["graph_metrics_json"]]
writeLines(toJSON(result, auto_unbox = TRUE, pretty = TRUE, na = "null", digits = NA), out)
cat(sprintf("wrote %s\n", out))
