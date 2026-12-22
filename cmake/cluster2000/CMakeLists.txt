# CLUSTER2000 (Paul Reasenberg, U.S. Geological Survey), downloaded from the
# USGS at build time, as its page states no terms. It is the oracle of
# seis.catalog.decluster_links for the oracle tests (never shipped in
# wheels) and is only run: seis's code was written without reading it.
# The copy that ISOLA bundles is another one and is not used.
include(FetchContent)
set(SEIS_CLUSTER2000_URL
  "https://escweb.wr.usgs.gov/content/software/cluster2000/cluster2000x.f"
  CACHE STRING "CLUSTER2000's Fortran source")
FetchContent_Declare(cluster2000_upstream
  URL ${SEIS_CLUSTER2000_URL}
  URL_HASH SHA256=c64d71ccf61c0e850ce30618d17acd2d9be3c6a5b2418cd1d04b79b758f982fe
  DOWNLOAD_NO_EXTRACT TRUE
)
FetchContent_MakeAvailable(cluster2000_upstream)

# gfortran refuses to compare two logicals with .eq., as line 387 does. (A
# program of its own, sed, as CMake's lists would split the source at its
# semicolons.)
set(CLUSTER2000_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/cluster2000x.f)
execute_process(
  COMMAND sed "387s/[.][eE][qQ][.]/.eqv./" ${cluster2000_upstream_SOURCE_DIR}/cluster2000x.f
  OUTPUT_FILE ${CLUSTER2000_SOURCE}
  COMMAND_ERROR_IS_FATAL ANY
)
add_executable(cluster2000x ${CLUSTER2000_SOURCE})
# (-w: no warnings, which would print its source)
target_compile_options(cluster2000x PRIVATE ${SEIS_LEGACY_FFLAGS} -O2 -w)
target_link_options(cluster2000x PRIVATE ${SEIS_STATIC_LINK_FLAGS})
seis_install_programs(cluster2000x)
