#!/usr/bin/env Rscript
# EMBED_M (gather): poem embedding metrics for every embedding of one dataset,
# scored against the DATA node's truth labels.
#
# Outputs, lineage columns first (src/fanin.R):
#   embedding_metrics_tsv        one row per (embedding, metric)
#   embedding_class_metrics_tsv  one row per (embedding, truth label, metric)
#
# Metrics need >= 2 labels (NA otherwise); a failed embedding keeps NA rows
# with its error.

suppressPackageStartupMessages({
  library(poem)
  library(jsonlite)
  library(data.table)
  library(obkit)
})
source("src/fanin.R")

args <- cli_schema("src/common/schema/EMBED_M.json") |>
  cli_outputs("embedding_metrics_tsv", "embedding_class_metrics_tsv") |>
  cli_parse()
print_cmdline()
print_args(args)
if (is.null(args$from_files)) stop("EMBED_M is a gather: --from-files is required")

# number of worker processes.
n_workers <- max(1L, suppressWarnings(as.integer(Sys.getenv("OMP_NUM_THREADS", "1"))),
                 na.rm = TRUE)


# Add or remove metrics here; must be valid for level = "dataset".
METRICS <- c(
  "meanSW",
  "meanClassSW",
  "pnSW",
  "minClassSW",
  "cdbw",
  "cohesion",
  "compactness",
  "sep",
  "dbcv"
)
# Per truth label; must be valid for level = "class".
CLASS_METRICS <- c("meanSW", "minSW", "pnSW")

# Score one embedding against the truth labels, aligned by cell_id.
score <- function(path, truth) {
  emb <- fread(path, header = TRUE)
  idx <- match(emb$cell_id, truth$cell_id)
  mask <- !is.na(idx)
  labels <- as.factor(truth$truths[idx[mask]])
  n_labels <- length(unique(labels))
  values <- setNames(rep(NA_real_, length(METRICS)), METRICS)
  counts <- table(as.character(labels))
  per_class <- NULL
  if (n_labels >= 2) {
    x <- emb[mask, !"cell_id"]
    result_df <- getEmbeddingMetrics(x, labels = labels, metrics = METRICS, level = "dataset")
    got <- intersect(METRICS, names(result_df))
    values[got] <- vapply(got, function(m) as.numeric(result_df[[m]][1]), numeric(1))
    cls <- getEmbeddingMetrics(x, labels = labels, metrics = CLASS_METRICS, level = "class")
    per_class <- rbindlist(lapply(CLASS_METRICS, function(m) data.table(
      label = as.character(cls$class), metric = m, value = as.numeric(cls[[m]])
    )))
    per_class[, label_n_cells := as.integer(counts[label])]
  }
  list(n_cells = sum(mask), n_labels = n_labels, n_dropped = sum(!mask), values = values,
       per_class = per_class)
}


members <- manifest_members(args$from_files, "embedding_tsv")
if (length(members) == 0L) stop(sprintf("no embedding_tsv member in %s", args$from_files))
truth <- fread(args$rawdata_clusters_truth, header = TRUE)
truth_labels <- sort(unique(as.character(na.omit(truth$truths))))
cat(sprintf("%d embeddings, %d labelled cells, %d worker(s)\n", length(members),
            nrow(truth), n_workers))

# Members are scored in parallel, one forked worker each.
scored <- parallel::mclapply(members, function(m) {
  t0 <- Sys.time()
  res <- tryCatch(score(m$files$embedding_tsv, truth), error = function(e) e)
  list(res = res, secs = as.numeric(difftime(Sys.time(), t0, units = "secs")))
}, mc.cores = min(n_workers, length(members)), mc.preschedule = FALSE)

rows <- vector("list", length(members))
class_rows <- vector("list", length(members))
for (i in seq_along(members)) {
  m <- members[[i]]
  lin <- member_lineage_cols(m, as = "embedding")
  s <- scored[[i]]
  # a worker that died (e.g. out of memory) comes back as a try-error or NULL
  if (inherits(s, "try-error") || is.null(s))
    s <- list(res = simpleError(paste("worker failed:", if (is.null(s)) "no result" else s)),
              secs = NA_real_)
  res <- s$res
  err <- if (inherits(res, "error")) conditionMessage(res) else NA_character_
  cat(sprintf("[%d/%d] %s.%s %s: %s (%.0fs)\n", i, length(members), lin$embedding_stage,
              lin$embedding, lin$embedding_params %||% "",
              if (is.na(err)) "ok" else paste("FAILED:", err), s$secs))
  if (!is.na(err)) {
    res <- list(n_cells = NA_integer_, n_labels = NA_integer_, n_dropped = NA_integer_,
                values = setNames(rep(NA_real_, length(METRICS)), METRICS))
  }
  rows[[i]] <- as.data.table(c(lin, list(
    n_cells = res$n_cells, n_labels = res$n_labels, n_dropped = res$n_dropped,
    metric = names(res$values), value = unname(res$values), error = err
  )))
  # a failed or unscorable embedding keeps one NA row per (truth label, metric)
  pc <- res$per_class %||% CJ(label = truth_labels, metric = CLASS_METRICS,
                              value = NA_real_, label_n_cells = NA_integer_)
  class_rows[[i]] <- as.data.table(c(lin, list(
    label = pc$label, label_n_cells = pc$label_n_cells, metric = pc$metric,
    value = pc$value, error = err
  )))
}

# Parameter columns differ between arms: fill leaves them empty where absent.
write_table <- function(rows, tail_cols, id) {
  table <- rbindlist(rows, fill = TRUE)
  setcolorder(table, c(setdiff(names(table), tail_cols), tail_cols))
  fwrite(table, args$outputs[[id]], sep = "\t", na = "")
  cat(sprintf("wrote %d rows: %s\n", nrow(table), args$outputs[[id]]))
}
write_table(rows, c("n_cells", "n_labels", "n_dropped", "metric", "value", "error"),
            "embedding_metrics_tsv")
write_table(class_rows, c("label", "label_n_cells", "metric", "value", "error"),
            "embedding_class_metrics_tsv")
