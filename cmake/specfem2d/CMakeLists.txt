# SPECFEM2D 8.1.0 (GPL-3.0-or-later), downloaded from its repository at build
# time (200 MB, most of it examples and manuals). It is the oracle of
# seis.synthetic.specfem2d for the oracle tests, never shipped in wheels.
#
# Built in double precision, in which seis computes, and without MPI: the
# partitioner it needs with MPI, Scotch, is too old for present C compilers.
include(ExternalProject)
ExternalProject_Add(specfem2d
  URL https://github.com/SPECFEM/specfem2d/archive/dc4b65367c46b957b3a82609944ef10159f58f93.tar.gz
  URL_HASH SHA256=b9f6fc77962313addf556b56422b3968581b0d19a1ea95ed73e66c7019904b21
  DOWNLOAD_NO_PROGRESS ON
  BUILD_IN_SOURCE ON
  CONFIGURE_COMMAND ./configure FC=${CMAKE_Fortran_COMPILER} CC=${CMAKE_C_COMPILER}
    --enable-double-precision --without-scotch
  BUILD_COMMAND make xmeshfem2D xspecfem2D
  INSTALL_COMMAND ""
  LOG_CONFIGURE ON
  LOG_BUILD ON
)
ExternalProject_Get_Property(specfem2d SOURCE_DIR)
install(PROGRAMS ${SOURCE_DIR}/bin/xmeshfem2D ${SOURCE_DIR}/bin/xspecfem2D
  DESTINATION ${SEIS_BIN_DIR})
