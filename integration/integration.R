#!/usr/bin/env Rscript
# Integration (batch-correction) metrics for omnibenchmark.
#
# Implementation notes
# --------------------
# - Aligns the corrected embedding against ground-truth cell-type labels (by cell_id) for
#   n_cells/n_labels/n_dropped bookkeeping — unchanged from the infrastructure-only slice.
# - Separately aligns the corrected embedding against per-cell *batch* labels (a different
#   piece of metadata than the cell-type truth above) to compute CellMixS batch-mixing
#   metrics: cms, entropy, isi. Batch labels are sourced from the pre-integration
#   rawdata_h5ad's obs/<batch_var> column, with batch_var named via properties_info — the
#   same source harmony.R (the INTG8 method stage) itself reads for batch correction.
# - ldf_diff_mean: CellMixS's ldfDiff, a local-structure-distortion metric — compares each
#   cell's local density factor (LDF) before vs. after integration. Needs a *second*,
#   pre-integration embedding (embedding_tsv, the joint pre-correction embedding) split per
#   batch, plus the corrected embedding as the "after" side.
# - CellMixS's locStructure/mixMetric remain out of scope: locStructure's `dim_red` argument is
#   dead code in the installed version (it always recomputes a fresh per-batch PCA from a raw
#   expression assay internally, so it can't consume a precomputed embedding like ldfDiff can),
#   and mixMetric wraps Seurat::MixingMetric (a much heavier dependency).

suppressPackageStartupMessages({
  library(jsonlite)
  library(data.table)
  library(rhdf5)
  library(yaml)
  library(SingleCellExperiment)
  library(CellMixS)
  library(obkit)
})

CMS_METRICS <- c("cms", "entropy", "isi")

# Params have no defaults: the plan passes every one.
#   n_neighbors      neighborhood size (CellMixS k) for cms/entropy/isi
#   n_dim            corrected-embedding dims used as the CellMixS subspace (clamped to the embedding's width)
#   cell_min         minimum cells per batch for cms's Anderson-Darling test (CellMixS docs: must be > 4)
#   ldf_n_neighbors  neighborhood size (CellMixS k) for ldfDiff
#   ldf_n_dim        pre/post dims for ldfDiff's LDF subspace (clamped to the embeddings' widths)
args <- cli_schema("src/common/schema/INTG8_M.json") |>
  cli_params(n_neighbors = "integer", n_dim = "integer", cell_min = "integer",
             ldf_n_neighbors = "integer", ldf_n_dim = "integer") |>
  cli_outputs("integration_metrics") |>
  cli_parse()
print_cmdline()
print_args(args)

corrected <- fread(args$corrected_tsv, header = TRUE)
truth <- fread(args$rawdata_clusters_truth, header = TRUE)
pcas <- fread(args$embedding_tsv, header = TRUE)

# Align the corrected embedding rows with truth labels by cell_id.
idx <- match(corrected$cell_id, truth$cell_id)
mask <- !is.na(idx)

n_cells <- sum(mask)
n_labels <- length(unique(truth$truths[idx[mask]]))
n_dropped <- sum(!mask)

dim_cols <- setdiff(colnames(corrected), "cell_id")

# Batch labels: a different source than the cell-type truth above. Some datasets declare no
# batch_var at all (e.g. "sc-mix"), in which case batch-mixing metrics aren't computable.
props <- yaml::read_yaml(args$properties_info)
batch_var <- props$batch_var
have_batch <- !is.null(batch_var) && nzchar(batch_var)

if (have_batch) {
  h5_cell_ids <- as.character(rhdf5::h5read(args$rawdata_h5ad, "obs/_index"))
  h5_batch_vals <- as.character(rhdf5::h5read(args$rawdata_h5ad, paste0("obs/", batch_var)))
  batch_dt <- data.table(cell_id = h5_cell_ids, batch = h5_batch_vals)

  idx_batch <- match(corrected$cell_id, batch_dt$cell_id)
  mask_metric <- mask & !is.na(idx_batch)
  n_batches <- length(unique(batch_dt$batch[idx_batch[mask_metric]]))

  idx_pcas <- match(corrected$cell_id, pcas$cell_id)
  mask_pre <- mask_metric & !is.na(idx_pcas)
} else {
  mask_metric <- rep(FALSE, nrow(corrected))
  n_batches <- 0L
  idx_pcas <- rep(NA_integer_, nrow(corrected))
  mask_pre <- rep(FALSE, nrow(corrected))
}

if (have_batch && n_batches >= 2 && sum(mask_metric) > 0) {
  emb <- as.matrix(corrected[mask_metric, ..dim_cols])
  rownames(emb) <- corrected$cell_id[mask_metric]

  batch_factor <- factor(batch_dt$batch[idx_batch[mask_metric]])

  sce <- SingleCellExperiment(
    reducedDims = list(PCA = emb),
    colData = DataFrame(batch = batch_factor, row.names = rownames(emb))
  )

  n_dim_eff <- min(args$n_dim, ncol(emb))

  sce <- evalIntegration(
    metrics = CMS_METRICS, sce = sce, group = "batch",
    dim_red = "PCA", n_dim = n_dim_eff, k = args$n_neighbors, cell_min = args$cell_min
  )

  cd <- colData(sce)
  scores <- list(
    cms_mean     = mean(cd$cms, na.rm = TRUE),
    entropy_mean = mean(cd$entropy, na.rm = TRUE),
    isi_mean     = mean(cd$isi, na.rm = TRUE)
  )
} else {
  scores <- setNames(as.list(rep(NA_real_, length(CMS_METRICS))), paste0(CMS_METRICS, "_mean"))
}

if (sum(mask_pre) > 0 && length(unique(batch_dt$batch[idx_batch[mask_pre]])) >= 2) {
  ids_pre       <- corrected$cell_id[mask_pre]
  dim_cols_pcas <- setdiff(colnames(pcas), "cell_id")
  emb_pre  <- as.matrix(pcas[idx_pcas[mask_pre], ..dim_cols_pcas]); rownames(emb_pre) <- ids_pre
  emb_post <- as.matrix(corrected[mask_pre, ..dim_cols]);           rownames(emb_post) <- ids_pre
  batch_factor_pre <- factor(batch_dt$batch[idx_batch[mask_pre]])

  min_batch_n   <- min(table(batch_factor_pre))
  k_ldf_eff     <- max(1L, min(args$ldf_n_neighbors, min_batch_n - 1L))
  n_dim_ldf_eff <- min(args$ldf_n_dim, ncol(emb_pre), ncol(emb_post))

  sce_pre_list <- lapply(levels(batch_factor_pre), function(b) {
    cells_b <- ids_pre[batch_factor_pre == b]
    SingleCellExperiment(
      reducedDims = list(PCA = emb_pre[cells_b, , drop = FALSE]),
      colData = DataFrame(row.names = cells_b)
    )
  })
  names(sce_pre_list) <- levels(batch_factor_pre)

  sce_combined <- SingleCellExperiment(
    reducedDims = list(PCA = emb_post),
    colData = DataFrame(batch = batch_factor_pre, row.names = ids_pre)
  )
  sce_combined <- ldfDiff(
    sce_pre_list = sce_pre_list, sce_combined = sce_combined, group = "batch",
    k = k_ldf_eff, dim_red = "PCA", dim_combined = "PCA", n_dim = n_dim_ldf_eff
  )
  ldf_diff_mean <- mean(colData(sce_combined)$diff_ldf, na.rm = TRUE)
} else {
  ldf_diff_mean <- NA_real_
}

result <- c(
  list(n_cells = n_cells, n_labels = n_labels, n_dropped = n_dropped, n_batches = n_batches),
  scores,
  list(ldf_diff_mean = ldf_diff_mean)
)
out <- args$outputs[["integration_metrics"]]
writeLines(toJSON(result, auto_unbox = TRUE, pretty = TRUE, na = "null"), out)
