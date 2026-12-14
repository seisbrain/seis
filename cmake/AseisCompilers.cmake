# Shared compiler settings for the legacy Fortran and C programs.
include(CheckFortranCompilerFlag)
include(CheckLinkerFlag)

# Flags that let old Fortran 77 code compile with current gfortran.
set(ASEIS_LEGACY_FFLAGS "")
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  list(APPEND ASEIS_LEGACY_FFLAGS -std=legacy)
  check_fortran_compiler_flag(-fallow-argument-mismatch ASEIS_HAS_ARG_MISMATCH)
  if(ASEIS_HAS_ARG_MISMATCH)
    list(APPEND ASEIS_LEGACY_FFLAGS -fallow-argument-mismatch)
  endif()
endif()

# Link the Fortran and C runtimes statically where possible so the programs
# run without a compiler installed. auditwheel/delocate bundle anything left.
set(ASEIS_STATIC_LINK_FLAGS "")
if(NOT APPLE)
  foreach(flag -static-libgfortran -static-libquadmath -static-libgcc)
    string(MAKE_C_IDENTIFIER "ASEIS_HAS${flag}" var)
    check_linker_flag(Fortran "${flag}" ${var})
    if(${var})
      list(APPEND ASEIS_STATIC_LINK_FLAGS ${flag})
    endif()
  endforeach()
endif()

# aseis_program(<target>) installs a program into the package.
function(aseis_install_programs)
  install(TARGETS ${ARGN} RUNTIME DESTINATION ${ASEIS_BIN_DIR})
endfunction()
