#!/usr/bin/env Rscript
# REPORT_PCA (global gather): render pca_report.qmd over the PCA_RESULTS table
# (pca_results_tsv, every PCA_M table concatenated) into one self-contained HTML file.

suppressPackageStartupMessages({
  library(jsonlite)
  library(obkit)
})

args <- cli_outputs("report_html") |>
  cli_parse()
print_cmdline()
print_args(args)

if (is.null(args$from_files)) stop("no --from-files given", call. = FALSE)
members <- fromJSON(args$from_files, simplifyVector = FALSE)$members
files <- unlist(lapply(members, function(m) m$files$pca_results_tsv))
if (length(files) != 1L)
  stop(sprintf("expected one pca_results_tsv in %s, got %d", args$from_files, length(files)),
       call. = FALSE)

work <- tempfile("pca_report_")
dir.create(work)
on.exit(unlink(work, recursive = TRUE), add = TRUE)
file.copy("report/pca_report.qmd", work)
writeLines(files, file.path(work, "inputs.txt"))

owd <- setwd(work)
status <- system2("quarto", c("render", "pca_report.qmd", "--to", "html"))
setwd(owd)
if (status != 0L) stop(sprintf("quarto render exited with status %d", status), call. = FALSE)

out <- args$outputs[["report_html"]]
if (!file.copy(file.path(work, "pca_report.html"), out, overwrite = TRUE))
  stop(sprintf("could not write %s", out), call. = FALSE)
cat(sprintf("wrote %s from %s\n", out, files))
