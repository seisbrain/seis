# HypoDD 2.1b (Felix Waldhauser). HypoDD carries no redistribution license
# and its README asks that modified code not be distributed, so aseis does
# not vendor it: the unmodified upstream source is downloaded at build time
# and only the array-size include files are regenerated, which the README
# allows for local use. Do not redistribute builds made with ASEIS_HYPODD=ON.
include(FetchContent)

set(ASEIS_HYPODD_URL
  "https://github.com/fwaldhauser/HypoDD/archive/fb40407fb768cbdc23a11e27bc841f5d4a98abb7.tar.gz"
  CACHE STRING "HypoDD source archive")
set(ASEIS_HYPODD_SHA256 "" CACHE STRING "Expected SHA256 of the HypoDD archive (optional)")

set(ASEIS_HYPODD_MAXEVE 10000 CACHE STRING "hypoDD MAXEVE (max events)")
set(ASEIS_HYPODD_MAXDATA 3000000 CACHE STRING "hypoDD MAXDATA (max observations)")
set(ASEIS_HYPODD_MAXEVE0 215 CACHE STRING "hypoDD MAXEVE0 (max events for SVD)")
set(ASEIS_HYPODD_MAXDATA0 100000 CACHE STRING "hypoDD MAXDATA0 (max observations for SVD)")
set(ASEIS_HYPODD_MAXLAY 50 CACHE STRING "hypoDD MAXLAY (max model layers)")
set(ASEIS_HYPODD_MAXSTA 1000 CACHE STRING "hypoDD MAXSTA (max stations)")
set(ASEIS_HYPODD_MAXCL 500 CACHE STRING "hypoDD MAXCL (max clusters)")
set(ASEIS_PH2DT_MEV 12000 CACHE STRING "ph2dt MEV (max events)")
set(ASEIS_PH2DT_MSTA 2600 CACHE STRING "ph2dt MSTA (max stations)")
set(ASEIS_PH2DT_MOBS 1000 CACHE STRING "ph2dt MOBS (max phases per event)")

set(fetch_args URL ${ASEIS_HYPODD_URL} DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
if(ASEIS_HYPODD_SHA256)
  list(APPEND fetch_args URL_HASH SHA256=${ASEIS_HYPODD_SHA256})
endif()
FetchContent_Declare(hypodd_upstream ${fetch_args})
FetchContent_MakeAvailable(hypodd_upstream)
set(HDD ${hypodd_upstream_SOURCE_DIR})

# Regenerate the include files with the requested array sizes.
set(HDD_INC ${CMAKE_CURRENT_BINARY_DIR}/include)
file(MAKE_DIRECTORY ${HDD_INC})
file(GLOB hdd_headers ${HDD}/include/*)
file(COPY ${hdd_headers} DESTINATION ${HDD_INC})

function(aseis_set_param file name value)
  file(READ ${file} text)
  set(pattern "([ (,\t&]${name}=[ \t]*)[0-9]+")
  string(REGEX MATCH "${pattern}" found "${text}")
  if(NOT found)
    message(FATAL_ERROR "Could not find ${name} in ${file}")
  endif()
  string(REGEX REPLACE "${pattern}" "\\1${value}" text "${text}")
  file(WRITE ${file} "${text}")
endfunction()

foreach(name MAXEVE MAXDATA MAXEVE0 MAXDATA0 MAXLAY MAXSTA MAXCL)
  aseis_set_param(${HDD_INC}/hypoDD.inc ${name} ${ASEIS_HYPODD_${name}})
endforeach()
foreach(name MEV MSTA MOBS)
  aseis_set_param(${HDD_INC}/ph2dt.inc ${name} ${ASEIS_PH2DT_${name}})
endforeach()

set(HDD_SRC ${HDD}/src/hypoDD)
set(HYPODD_F
  hypoDD.f aprod.f cluster1.f covar.f datum.f delaz.f delaz2.f direct1.f
  dist.f dtres.f exist.f freeunit.f getdata.f getinp.f getinp2.f ifindi.f
  indexxi.f juliam.f lsfit_lsqr.f lsfit_svd.f lsqr.f matmult1.f matmult2.f
  matmult3.f mdian1.f normlz.f partials.f ran.f redist.f refract.f
  resstat.f scopy.f sdc2.f setorg.f skip.f snrm2.f sort.f sorti.f sscal.f
  svd.f tiddid.f trialsrc.f trimlen.f ttime.f vmodel.f weighting.f
  get_vel3d.f partials_3d.f setorg_3d.f ray_3d.f partials_1dmm.f
  partials_1dsr.f nval.f datetime_.c hypot_.c)
list(TRANSFORM HYPODD_F PREPEND ${HDD_SRC}/)

set(PH2DT_SRC ${HDD}/src/ph2dt)
set(PH2DT_F
  ph2dt.f cluster.f delaz.f ifindi.f indexx.f indexxi.f sorti.f trimlen.f
  rpad_.c datetime_.c)
list(TRANSFORM PH2DT_F PREPEND ${PH2DT_SRC}/)

add_executable(hypoDD ${HYPODD_F})
add_executable(ph2dt ${PH2DT_F})
foreach(target hypoDD ph2dt)
  # The generated include directory must come before upstream's.
  target_include_directories(${target} BEFORE PRIVATE ${HDD_INC})
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:Fortran>:${ASEIS_LEGACY_FFLAGS}>
    $<$<COMPILE_LANGUAGE:C>:-std=gnu89>)
  target_link_options(${target} PRIVATE ${ASEIS_STATIC_LINK_FLAGS})
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE Fortran)
endforeach()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(hypoDD PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-mcmodel=medium>)
endif()

aseis_install_programs(hypoDD ph2dt)
