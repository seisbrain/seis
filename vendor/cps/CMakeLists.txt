# Computer Programs in Seismology (Robert B. Herrmann, MIT): the wavenumber
# integration programs hprep96, hspec96 and hpulse96, and the surface-wave
# programs srfdis96, srfdrr96 and srfdrl96, built for seis's differential
# tests. Compiled as the original Makefile does (gfortran -frecord-marker=4
# -O), so the binary files between the programs match.
set(CPS ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(CPS_COMMON ${CPS}/mchdep.f ${CPS}/lgstr.f ${CPS}/mnmarg.f ${CPS}/mgtarg.f)
add_executable(hprep96 ${CPS}/hprep96.f ${CPS}/tgetmod.f ${CPS_COMMON})
add_executable(hspec96 ${CPS}/hspec96.f ${CPS}/igetmod.f ${CPS_COMMON})
add_executable(hpulse96 ${CPS}/hpulse96.f ${CPS}/f96subf.f ${CPS_COMMON})
add_executable(srfdis96 ${CPS}/srfdis96.f ${CPS}/igetmod.f ${CPS}/mchdep.f ${CPS}/lgstr.f)
add_executable(srfdrr96 ${CPS}/srfdrr96.f ${CPS}/mchdep.f)
add_executable(srfdrl96 ${CPS}/srfdrl96.f ${CPS}/mchdep.f)
set(CPS_PROGRAMS hprep96 hspec96 hpulse96 srfdis96 srfdrr96 srfdrl96)
foreach(target ${CPS_PROGRAMS})
  target_compile_options(${target} PRIVATE ${SEIS_LEGACY_FFLAGS}
    $<$<COMPILE_LANG_AND_ID:Fortran,GNU>:-frecord-marker=4>)
  target_link_options(${target} PRIVATE ${SEIS_STATIC_LINK_FLAGS})
endforeach()
seis_install_programs(${CPS_PROGRAMS})
