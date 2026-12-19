# HASH v1.2 (Hardebeck & Shearer), built for seis.
set(HASH_SUBS
  fmech_subs.f fmamp_subs.f pol_subs.f uncert_subs.f util_subs.f vel_subs.f)

add_library(hash_subs OBJECT ${HASH_SUBS})
target_compile_options(hash_subs PRIVATE ${SEIS_LEGACY_FFLAGS})

# Two local variables that HASH reads before it sets them change its results
# (vendor/README.md, "Modifications"):
# - FOCALAMP_MC (fmamp_subs.f) sets its table step `astep` only on the call
#   that builds its saved tables. At -O0 every later call reads a stale stack
#   slot and ignores the S/P ratios; -O1 and up fold in the first call's
#   value by chance. -fno-automatic keeps the first call's value.
# - MECH_ROT (uncert_subs.f) reads `iuse` unset when its rotation axis is
#   NaN, and its result index `irot` when no form gives an angle below 180
#   degrees, as for many mechanisms compared with themselves.
#   -finit-integer=1 sets both to 1 on every call, as in the earlier -O3
#   build. A stale `iuse` can index out of bounds (a segmentation fault at
#   -O0), and a stale value of either can silently change a result.
# Not -finit-local-zero: a zero `astep` ignores the S/P ratios too, and a
# zero `iuse` indexes out of bounds.
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(fmamp_subs.f PROPERTIES
    COMPILE_OPTIONS -fno-automatic)
  set_source_files_properties(uncert_subs.f PROPERTIES
    COMPILE_OPTIONS -finit-integer=1)
else()
  message(WARNING "hash_seis is checked only with GNU Fortran; with "
    "${CMAKE_Fortran_COMPILER_ID} its results may depend on the optimisation "
    "level (vendor/hash/CMakeLists.txt)")
endif()

add_executable(hash_seis seis_driver.f $<TARGET_OBJECTS:hash_subs>)
target_compile_options(hash_seis PRIVATE ${SEIS_LEGACY_FFLAGS})
target_link_options(hash_seis PRIVATE ${SEIS_STATIC_LINK_FLAGS})

seis_install_programs(hash_seis)
