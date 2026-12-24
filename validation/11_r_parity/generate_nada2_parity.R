# NADA2::ros reference output for ndimpute, on the same 60 datasets as nada_ros.csv.
#
# Requires: R, NADA2 (CRAN; 2.x has its own ros(), independent of NADA).
# Usage (from this directory):  Rscript generate_nada2_parity.R
#
# Like NADA::ros, NADA2::ros returns $modeled SORTED, without a row index. It is
# mapped back to rows here in row order within ties, as in generate_r_parity.R.

d <- read.csv("data/nada_ros.csv")
out <- lapply(split(d, d$dataset), function(g) {
  # "identity", not NULL: NADA2 2.0.2 fails on NULL (it looks for an undefined trueT)
  ft <- if (g$dist[1] == "lognormal") "log" else "identity"
  rt <- if (g$dist[1] == "lognormal") "exp" else "identity"
  r <- suppressWarnings(NADA2::ros(g$value, g$censored, forwardT = ft, reverseT = rt))
  ix <- order(g$value)
  g$r_pp[ix] <- r$pp
  g$r_modeled[ix] <- r$modeled
  g
})
out <- do.call(rbind, out)
cat("NADA2", as.character(packageVersion("NADA2")), "- max |NADA2 - NADA| =",
    max(abs(out$r_modeled - d$r_modeled)), "\n")
write.csv(out, "data/nada2_ros.csv", row.names = FALSE)
