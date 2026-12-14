# GrowClust (Daniel Trugman, GPL-3), Fortran 90 version, built for aseis.
set(GC ${CMAKE_CURRENT_SOURCE_DIR}/SRC)
add_executable(growclust
  ${GC}/grow_params.f90 ${GC}/input_subs.f90 ${GC}/vel_subs.f90
  ${GC}/stats_subs.f90 ${GC}/growclust.f90)
set_target_properties(growclust PROPERTIES
  Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mod)
# Large static arrays (see grow_params.f90) need the medium code model on
# x86-64 Linux.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(growclust PRIVATE -mcmodel=medium)
endif()
target_link_options(growclust PRIVATE ${ASEIS_STATIC_LINK_FLAGS})
aseis_install_programs(growclust)
