# NonLinLoc (Anthony Lomax, GPL-3), built for seis.
# Mirrors src/CMakeLists.txt from upstream, for the three programs that seis
# runs.
set(NLL ${CMAKE_CURRENT_SOURCE_DIR}/src)

include_directories(
  ${NLL}/include ${NLL}/alomax_matrix ${NLL}/geometry
  ${NLL}/matrix_statistics ${NLL}/ran1 ${NLL}/octtree ${NLL}/io
  ${NLL}/io/jReadWrite ${NLL})
add_compile_definitions(LOC2SSST_CLUGE)
add_compile_options(-w)
# The code uses pre-C23 function declarations (C23 is the gcc 15 default).
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-std=gnu17)
endif()
link_libraries(m)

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

add_executable(NLLoc ${NLL}/NLLoc_main.c $<TARGET_OBJECTS:nll_nlloc1>
  $<TARGET_OBJECTS:nll_grid> $<TARGET_OBJECTS:nll_loc>)
add_executable(Vel2Grid ${NLL}/Vel2Grid1.c $<TARGET_OBJECTS:nll_velmod>
  $<TARGET_OBJECTS:nll_grid>)
add_executable(Grid2Time ${NLL}/Grid2Time1.c $<TARGET_OBJECTS:nll_time3d>
  $<TARGET_OBJECTS:nll_grid>)

seis_install_programs(NLLoc Vel2Grid Grid2Time)
