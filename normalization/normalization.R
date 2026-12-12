#!/usr/bin/env Rscript
# Normalization metric for omnibenchmark.
#
# Measures the influence of size factors on an embedding using canonical
# correlation. Smaller values indicate less sequencing-depth confounding.
# Embedding columns are taken positionally, so any producer's dimension
# naming (PC*, dim_*) works.

suppressPackageStartupMessages({
  library(jsonlite)
  library(data.table)
  library(obkit)
})

args <- cli_schema("src/common/schema/NORM_M.json") |>
  cli_outputs("normalization_metrics") |>
  cli_parse()
print_cmdline()
print_args(args)

pca <- fread(args$embedding_tsv, header = TRUE)
size_factors <- fread(args$size_factor_tsv, header = TRUE)

# Align size factors to the PCA row order by cell_id.
idx <- match(pca$cell_id, size_factors$cell_id)
size_factor <- size_factors$size_factor[idx]

pc_cols <- setdiff(names(pca), "cell_id")
n_pcs_used <- min(10L, length(pc_cols))
selected_pc_columns <- pc_cols[seq_len(n_pcs_used)]
pca_matrix <- as.matrix(pca[, ..selected_pc_columns])

rho <- stats::cancor(
  pca_matrix,
  matrix(size_factor, ncol = 1)
)$cor[1]

result <- list(
  canonical_correlation = as.numeric(rho),
  n_pcs_used = n_pcs_used,
  n_cells = nrow(pca_matrix)
)

out <- args$outputs[["normalization_metrics"]]
writeLines(toJSON(result, auto_unbox = TRUE, pretty = TRUE), out)
