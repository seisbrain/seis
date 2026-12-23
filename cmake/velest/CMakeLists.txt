# VELEST (Edi Kissling and others, ETH Zurich), downloaded from ETH at build
# time, as it states no licence. It is the oracle of
# seis.locate.invert_velocity_model for the oracle tests (never shipped in
# wheels) and is only run: seis's code was written without reading it.
include(FetchContent)
set(SEIS_VELEST_URL
  "https://ethz.ch/content/dam/ethz/special-interest/erdw/geophysics/seismology-and-geodynamics-dam/document/velest.tar"
  CACHE STRING "VELEST's archive")
FetchContent_Declare(velest_upstream
  URL ${SEIS_VELEST_URL}
  URL_HASH SHA256=d249d80ee3d0e36605d2395277eaaf50097bfa6a571fa95d1f423e5f25f80469
)
FetchContent_MakeAvailable(velest_upstream)

# (clock.c: calls that are not of gfortran's, which its guide says to take out)
add_executable(velest ${velest_upstream_SOURCE_DIR}/velest.f clock.c)
# -fdec reads a FORMAT that gfortran refuses; -w prints no warnings, which
# would show its source.
target_compile_options(velest PRIVATE
  $<$<COMPILE_LANGUAGE:Fortran>:${SEIS_LEGACY_FFLAGS} -O1 -w -fdec
  -fno-automatic -finit-local-zero>)
target_link_options(velest PRIVATE ${SEIS_STATIC_LINK_FLAGS})
seis_install_programs(velest)
