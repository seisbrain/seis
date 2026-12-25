# NonLinLoc (Anthony Lomax, GPL-3), built for seis.
# Mirrors src/CMakeLists.txt from upstream, for the three programs that seis
# runs.
set(NLL ${CMAKE_CURRENT_SOURCE_DIR}/src)

set(NLL_INCLUDES
  ${NLL}/include ${NLL}/alomax_matrix ${NLL}/geometry
  ${NLL}/matrix_statistics ${NLL}/ran1 ${NLL}/octtree ${NLL}/io
  ${NLL}/io/jReadWrite ${NLL})
set(NLL_DEFINES LOC2SSST_CLUGE)
set(NLL_OPTIONS -w)
# The code uses pre-C23 function declarations (C23 is the gcc 15 default).
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  list(APPEND NLL_OPTIONS -std=gnu17)
endif()

add_library(nll_grid OBJECT
  ${NLL}/GridLib.c ${NLL}/util.c ${NLL}/geo.c ${NLL}/octtree/octtree.c
  ${NLL}/io/json_io.c ${NLL}/io/jReadWrite/source/jRead.c
  ${NLL}/io/jReadWrite/source/jWrite.c ${NLL}/alomax_matrix/alomax_matrix.c
  ${NLL}/alomax_matrix/eigv.c ${NLL}/alomax_matrix/alomax_matrix_svd.c
  ${NLL}/matrix_statistics/matrix_statistics.c ${NLL}/vector/vector.c
  ${NLL}/ran1/ran1.c ${NLL}/map_project.c)
add_library(nll_loc OBJECT
  ${NLL}/calc_crust_corr.c ${NLL}/velmod.c ${NLL}/NLLocLib.c
  ${NLL}/GridMemLib.c ${NLL}/phaselist.c ${NLL}/loclist.c
  ${NLL}/otime_limit.c)
add_library(nll_nlloc1 OBJECT ${NLL}/NLLoc1.c)
add_library(nll_velmod OBJECT ${NLL}/velmod.c)
add_library(nll_time3d OBJECT ${NLL}/Time_3d_NLL_multiSource.c)
target_compile_definitions(nll_time3d PRIVATE NO_IEEE_PROTOCOL)
set(NLL_OBJECT_LIBS nll_grid nll_loc nll_nlloc1 nll_velmod nll_time3d)

# program name, main source, object libraries
set(NLL_PROGRAMS
  "NLLoc|NLLoc_main.c|nll_nlloc1 nll_grid nll_loc"
  "Vel2Grid|Vel2Grid1.c|nll_velmod nll_grid"
  "Grid2Time|Grid2Time1.c|nll_time3d nll_grid")

set(NLL_TARGETS "")
foreach(spec IN LISTS NLL_PROGRAMS)
  string(REPLACE "|" ";" parts "${spec}")
  list(GET parts 0 name)
  list(GET parts 1 main)
  list(GET parts 2 libs)
  separate_arguments(libs)
  set(objects "")
  foreach(lib IN LISTS libs)
    list(APPEND objects $<TARGET_OBJECTS:${lib}>)
  endforeach()
  add_executable(${name} ${NLL}/${main} ${objects})
  list(APPEND NLL_TARGETS ${name})
endforeach()

foreach(target IN LISTS NLL_OBJECT_LIBS NLL_TARGETS)
  target_include_directories(${target} PRIVATE ${NLL_INCLUDES})
  target_compile_definitions(${target} PRIVATE ${NLL_DEFINES})
  target_compile_options(${target} PRIVATE ${NLL_OPTIONS})
endforeach()
foreach(target IN LISTS NLL_TARGETS)
  target_link_libraries(${target} PRIVATE m)
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE C)
endforeach()

seis_install_programs(${NLL_TARGETS})
