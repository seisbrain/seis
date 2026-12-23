cmake_minimum_required(VERSION 3.20)
project(seis LANGUAGES C Fortran)

# Compiled programs are installed into the Python package (seis/bin) and
# run as subprocesses by the Python wrappers.
set(SEIS_BIN_DIR "seis/bin" CACHE STRING "Install directory of the programs")

option(SEIS_HASH "Build HASH" ON)
option(SEIS_HYPOINVERSE "Build Hypoinverse" ON)
option(SEIS_NONLINLOC "Build NonLinLoc" ON)
option(SEIS_GROWCLUST "Build GrowClust" ON)
# QSEIS: its Numerical Recipes routines are downloaded at build time (see
# vendor/qseis/CMakeLists.txt), so builds with it must not be redistributed.
option(SEIS_QSEIS "Build QSEIS (downloads its Numerical Recipes routines)" OFF)
option(SEIS_CPS "Build hprep96, hspec96, hpulse96, srfdis96, srfdrr96, srfdrl96 and sacmft96 (Computer Programs in Seismology)" ON)
option(SEIS_REAL "Build REAL" ON)
# HypoDD has no redistribution license, so it is fetched from its upstream
# repository and built only on request. Wheels built with this option must
# not be redistributed.
option(SEIS_HYPODD "Fetch and build HypoDD (local use only)" OFF)
# ISOLA (CC BY 4.0) is fetched from Zenodo for the oracle tests only.
option(SEIS_ISOLA "Fetch and build ISOLA (oracle tests)" OFF)
# CLUSTER2000 (no terms stated) is fetched from the USGS for the oracle tests
# only.
option(SEIS_CLUSTER2000 "Fetch and build CLUSTER2000 (oracle tests)" OFF)
# VELEST (no licence stated) is fetched from ETH for the oracle tests only.
option(SEIS_VELEST "Fetch and build VELEST (oracle tests)" OFF)
# SPECFEM2D (GPL-3.0-or-later) is fetched for the oracle tests only.
option(SEIS_SPECFEM2D "Fetch and build SPECFEM2D (oracle tests)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(cmake/SeisCompilers.cmake)

if(SEIS_HASH)
  add_subdirectory(vendor/hash)
endif()
if(SEIS_HYPOINVERSE)
  add_subdirectory(vendor/hypoinverse)
endif()
if(SEIS_NONLINLOC)
  add_subdirectory(vendor/nonlinloc)
endif()
if(SEIS_GROWCLUST)
  add_subdirectory(vendor/growclust)
endif()
if(SEIS_QSEIS)
  add_subdirectory(vendor/qseis)
endif()
if(SEIS_CPS)
  add_subdirectory(vendor/cps)
endif()
if(SEIS_REAL)
  add_subdirectory(vendor/real)
endif()
if(SEIS_HYPODD)
  add_subdirectory(cmake/hypodd)
endif()
if(SEIS_ISOLA)
  add_subdirectory(cmake/isola)
endif()
if(SEIS_CLUSTER2000)
  add_subdirectory(cmake/cluster2000)
endif()
if(SEIS_VELEST)
  add_subdirectory(cmake/velest)
endif()
if(SEIS_SPECFEM2D)
  add_subdirectory(cmake/specfem2d)
endif()
