# ISOLA-BaBoo 2024 (Jiří Zahradník and Efthimios Sokos), CC BY 4.0, Zenodo
# doi:10.5281/zenodo.16745285. seis does not vendor it: the Fortran release
# is downloaded at build time, its MD5 checked, and three programs built for
# the oracle tests of seis.source.isola (never shipped in wheels):
# isola_nocova (the inversion without a data covariance), isola_gr_xyz
# (Green's functions) and isola_elemse (elementary seismograms).
# isola_cova needs Intel MKL and is not built. The release's Event20 example
# (records, elementary seismograms and results) is downloaded too, for the
# same tests, which find it under _deps/isola_event20-src.
include(FetchContent)

set(SEIS_ISOLA_URL
  "https://zenodo.org/api/records/16745285/files/ISOLA-BaBoo_FORTRAN_2024.zip/content"
  CACHE STRING "ISOLA-BaBoo 2024 Fortran release")
set(SEIS_ISOLA_MD5 "9b34ce2aa74a107ee2daf3892cfd9712"
  CACHE STRING "Expected MD5 of the ISOLA release (Zenodo's checksum)")

FetchContent_Declare(isola_upstream
  URL ${SEIS_ISOLA_URL}
  URL_HASH MD5=${SEIS_ISOLA_MD5}
  DOWNLOAD_NAME ISOLA-BaBoo_FORTRAN_2024.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(isola_upstream)

set(SEIS_ISOLA_EXAMPLE_URL
  "https://zenodo.org/api/records/16745285/files/EXAMPLE_Event20.zip/content"
  CACHE STRING "The Event20 example of ISOLA-BaBoo 2024")
set(SEIS_ISOLA_EXAMPLE_MD5 "4f2bf4e6443d7a3ff1b667ef2b00734f"
  CACHE STRING "Expected MD5 of the Event20 example (Zenodo's checksum)")
FetchContent_Declare(isola_event20
  URL ${SEIS_ISOLA_EXAMPLE_URL}
  URL_HASH MD5=${SEIS_ISOLA_EXAMPLE_MD5}
  DOWNLOAD_NAME EXAMPLE_Event20.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(isola_event20)
set(ISO ${isola_upstream_SOURCE_DIR})

# Build from copies: without the release's compiled module files (*.mod,
# of another compiler), without DOS end-of-file marks (Ctrl-Z), and with
# lower-case copies of the include files that the sources name in lower
# case (param.inc, dimen1.inc, dimen2.inc).
set(ISO_SRC ${CMAKE_CURRENT_BINARY_DIR}/src)
file(MAKE_DIRECTORY ${ISO_SRC})
string(ASCII 26 dos_eof)
file(GLOB iso_files ${ISO}/*.for ${ISO}/*.FOR ${ISO}/*.inc ${ISO}/*.INC)
foreach(f ${iso_files})
  get_filename_component(name ${f} NAME)
  file(READ ${f} text)
  string(REPLACE "${dos_eof}" "" text "${text}")
  file(WRITE ${ISO_SRC}/${name} "${text}")
  string(TOLOWER ${name} lower)
  if(NOT lower STREQUAL name)
    file(WRITE ${ISO_SRC}/${lower} "${text}")
  endif()
endforeach()

set(ISO_FFLAGS ${SEIS_LEGACY_FFLAGS} -O2 -ffixed-line-length-none -Wno-tabs)

function(seis_isola_program target source)
  add_executable(${target} ${ISO_SRC}/${source})
  set_source_files_properties(${ISO_SRC}/${source} PROPERTIES Fortran_FORMAT FIXED)
  target_include_directories(${target} PRIVATE ${ISO_SRC})
  target_compile_options(${target} PRIVATE ${ISO_FFLAGS})
  target_link_options(${target} PRIVATE ${SEIS_STATIC_LINK_FLAGS})
  set_target_properties(${target} PROPERTIES
    Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/modules/${target})
endfunction()

seis_isola_program(isola_nocova isola_nocova.for)
seis_isola_program(isola_gr_xyz gr_xyz.for)
seis_isola_program(isola_elemse elemse.for)
seis_install_programs(isola_nocova isola_gr_xyz isola_elemse)
