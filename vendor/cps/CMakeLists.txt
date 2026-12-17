# Computer Programs in Seismology (Robert B. Herrmann, MIT): the wavenumber
# integration programs hprep96, hspec96 and hpulse96, built for seis's
# differential tests. Compiled as the original Makefile does
# (gfortran -frecord-marker=4 -O), so the binary spectra files match.
set(CPS ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(CPS_COMMON ${CPS}/mchdep.f ${CPS}/lgstr.f ${CPS}/mnmarg.f ${CPS}/mgtarg.f)
add_executable(hprep96 ${CPS}/hprep96.f ${CPS}/tgetmod.f ${CPS_COMMON})
add_executable(hspec96 ${CPS}/hspec96.f ${CPS}/igetmod.f ${CPS_COMMON})
add_executable(hpulse96 ${CPS}/hpulse96.f ${CPS}/f96subf.f ${CPS_COMMON})
foreach(target hprep96 hspec96 hpulse96)
  target_compile_options(${target} PRIVATE ${SEIS_LEGACY_FFLAGS}
    $<$<COMPILE_LANG_AND_ID:Fortran,GNU>:-frecord-marker=4>)
  target_link_options(${target} PRIVATE ${SEIS_STATIC_LINK_FLAGS})
endforeach()
seis_install_programs(hprep96 hspec96 hpulse96)
