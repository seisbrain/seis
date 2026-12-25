# QSEIS 2006a (Rongjiang Wang, GFZ Potsdam), from Pyrocko's fomosto-qseis,
# GPL-3, built for seis as the oracle of seis.synthetic.qseis.
#
# fomosto-qseis also bundles four Numerical Recipes routines (bessj.f,
# bessj0.f, bessj1.f, four1.f). Numerical Recipes code cannot be
# redistributed under the GPL, so seis does not vendor them: they are
# downloaded from the same upstream commit at build time, checked against
# their SHA-256 digests, and only compiled into this local test oracle.
# Builds of this target must not be redistributed.
set(QSEIS_COMMIT 48f2b6bd7ae4f02ade89bb5d2e283ed2156d1208)
set(QSEIS_URL "https://raw.githubusercontent.com/pyrocko/fomosto-qseis/${QSEIS_COMMIT}/src"
  CACHE STRING "Base URL of the fomosto-qseis sources at the pinned commit")
set(QSEIS_NR
  "bessj.f=13ec4cfea79ca49d8d342c5a54ffd1c9ff369a610a1026fe05a6e9da367b364f"
  "bessj0.f=d73341740b9c8d4ed22a1dd8d604e2a924f3553dbe1983fc059b53187725b3d4"
  "bessj1.f=46677187f9c1827b8185841fbced7f28df33cf0bd41b76d9146b1788dd3b68a5"
  "four1.f=cc2e65c7c0d4e027f0a2b4c0b224498c06375cd304d97a4ac7496baf3a26dde3")
set(nr_sources "")
foreach(entry ${QSEIS_NR})
  string(REPLACE "=" ";" parts "${entry}")
  list(GET parts 0 name)
  list(GET parts 1 digest)
  set(dest ${CMAKE_CURRENT_BINARY_DIR}/upstream/${name})
  # With EXPECTED_HASH an existing file is checked, and kept only if it
  # matches.
  file(DOWNLOAD ${QSEIS_URL}/${name} ${dest}
    EXPECTED_HASH SHA256=${digest} TLS_VERIFY ON STATUS status)
  list(GET status 0 code)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "Could not download ${QSEIS_URL}/${name}: ${status}")
  endif()
  list(APPEND nr_sources ${dest})
endforeach()

set(QS ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(qseis
  ${QS}/qsmatrix0.f ${QS}/caxcb.f ${QS}/cdgemp.f ${QS}/cmemcpy.f
  ${QS}/qsam2ve.f ${QS}/qsbsj.f ${QS}/qsfftinv.f ${QS}/qsgetinp.f
  ${QS}/qshksh.f ${QS}/qskern.f ${QS}/qslayer.f ${QS}/qsmain.f
  ${QS}/qsmultis.f ${QS}/qspsv.f ${QS}/qsqmodel.f ${QS}/qssh.f
  ${QS}/qssource.f ${QS}/qssublay.f ${QS}/qsve2am.f ${QS}/qswavelet.f
  ${QS}/qswaveno.f ${QS}/qswvint.f ${QS}/taper.f ${QS}/wavelet.f
  ${QS}/skip_comments.f ${nr_sources})
target_include_directories(qseis PRIVATE ${QS})
target_compile_options(qseis PRIVATE ${SEIS_LEGACY_FFLAGS})
# The Green's function arrays (qsglobal.h) need the medium code model on
# x86-64 Linux.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(qseis PRIVATE -mcmodel=medium)
endif()
target_link_options(qseis PRIVATE ${SEIS_STATIC_LINK_FLAGS})
seis_install_programs(qseis)
