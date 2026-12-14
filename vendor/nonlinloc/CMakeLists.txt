# NonLinLoc (Anthony Lomax, GPL-3), built for aseis.
# Mirrors src/CMakeLists.txt from upstream, without the test programs, and
# installs the programs into the Python package.
set(NLL ${CMAKE_CURRENT_SOURCE_DIR}/src)

set(NLL_INCLUDES
  ${NLL}/include ${NLL}/alomax_matrix ${NLL}/geometry
  ${NLL}/matrix_statistics ${NLL}/ran1 ${NLL}/octtree ${NLL}/io
  ${NLL}/io/jReadWrite ${NLL})
set(NLL_DEFINES LOC2SSST_CLUGE GMT_VER_5)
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
add_library(nll_phslist OBJECT ${NLL}/phaselist.c ${NLL}/loclist.c)
add_library(nll_nlloc1 OBJECT ${NLL}/NLLoc1.c)
add_library(nll_velmod OBJECT ${NLL}/velmod.c)
add_library(nll_time3d OBJECT ${NLL}/Time_3d_NLL_multiSource.c)
target_compile_definitions(nll_time3d PRIVATE NO_IEEE_PROTOCOL)
add_library(nll_graph OBJECT ${NLL}/GridGraphLib.c)
add_library(nll_crust OBJECT ${NLL}/calc_crust_corr.c)
set(NLL_OBJECT_LIBS nll_grid nll_loc nll_phslist nll_nlloc1 nll_velmod
  nll_time3d nll_graph nll_crust)

# program name, main source, object libraries
set(NLL_PROGRAMS
  "NLLoc|NLLoc_main.c|nll_nlloc1 nll_grid nll_loc"
  "Vel2Grid|Vel2Grid1.c|nll_velmod nll_grid"
  "Vel2Grid3D|Vel2Grid3D.c|nll_velmod nll_grid"
  "Grid2Time|Grid2Time1.c|nll_time3d nll_grid"
  "Time2Angles|Time2Angles1.c|nll_grid"
  "Grid2GMT|Grid2GMT.c|nll_graph nll_grid"
  "LocSum|LocSum.c|nll_grid"
  "Time2EQ|Time2EQ1.c|nll_grid"
  "hypoe2hyp|hypoe2hyp.c|nll_grid"
  "fpfit2hyp|fpfit2hyp.c|nll_grid"
  "PhsAssoc|PhsAssoc.c|nll_crust nll_grid"
  "oct2grid|oct2grid.c|nll_grid"
  "interface2fmm|interface2fmm.c|nll_velmod nll_grid"
  "fmm2grid|fmm2grid.c|nll_velmod nll_grid"
  "scat2latlon|scat2latlon.c|nll_grid"
  "GridCascadingDecimate|GridCascadingDecimate.c|nll_grid"
  "sphfd_SWR_NLL|sphfd_SWR_NLL.c|nll_grid"
  "grid2scat|grid2scat.c|nll_grid"
  "Loc2ssst|Loc2ssst.c|nll_grid nll_phslist"
  "NLDiffLoc|NLDiffLoc.c|nll_grid nll_loc"
  "Loc2ddct|Loc2ddct.c|nll_grid"
  "loc_combine|loc_combine.c|nll_grid nll_phslist"
  "GridCut|GridCut.c|nll_grid")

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

aseis_install_programs(${NLL_TARGETS})
