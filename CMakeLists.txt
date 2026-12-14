cmake_minimum_required(VERSION 3.20)
project(aseis LANGUAGES C Fortran)

# Compiled programs are installed into the Python package (aseis/bin) and
# run as subprocesses by the Python wrappers.
set(ASEIS_BIN_DIR "aseis/bin" CACHE STRING "Install directory of the programs")

option(ASEIS_HASH "Build HASH" ON)
option(ASEIS_HYPOINVERSE "Build Hypoinverse" ON)
option(ASEIS_NONLINLOC "Build NonLinLoc" ON)
option(ASEIS_GROWCLUST "Build GrowClust" ON)
# HypoDD has no redistribution license, so it is fetched from its upstream
# repository and built only on request. Wheels built with this option must
# not be redistributed.
option(ASEIS_HYPODD "Fetch and build HypoDD (local use only)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(cmake/AseisCompilers.cmake)

if(ASEIS_HASH)
  add_subdirectory(vendor/hash)
endif()
if(ASEIS_HYPOINVERSE)
  add_subdirectory(vendor/hypoinverse)
endif()
if(ASEIS_NONLINLOC)
  add_subdirectory(vendor/nonlinloc)
endif()
if(ASEIS_GROWCLUST)
  add_subdirectory(vendor/growclust)
endif()
if(ASEIS_HYPODD)
  add_subdirectory(cmake/hypodd)
endif()
